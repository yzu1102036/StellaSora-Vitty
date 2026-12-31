"""Phase A Flagship: 阿维《刷记录焚绝》(BV1jgu96BEHe) + 877 Active Slot-Blocking POMDP Policy.

Attribution:
- High-level human speedrun record-farming strategy ("开局凹高跨度有效牌 + 650必博 +
  1级机制牌严锁不升供体 + 877主动卡位降权 + 一店留补货 + 禁买400/320大音符包 +
  45币半价短板音符稳彩 + 180档强化机防4->5溢出与5->6清池"):
  UP主 阿维art (https://www.bilibili.com/video/BV1jgu96BEHe).
- Exact R4 role selection weights (400..4 / 300..3), old-card binomial q(c), and
  EnhanceBelief +2 posterior integration: Tower-Research (dango636) / CALIBRATION.md §4-§10.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import (
    ActionScoreBreakdown,
    ActionType,
    CanonicalRunState,
    DecisionContext,
    DecisionKind,
    DomainAction,
    EarlyExitConfig,
    EventOptionView,
    ObjectiveConfig,
    PolicyDecision,
    PotentialCardView,
    ShopGoodView,
)


@dataclass(frozen=True, slots=True)
class RoleProgress:
    role_slot: int
    tau: int
    owned_count: int
    opened_lv6: int
    unopened_lv6: int
    rem_lv6_gap: int
    opened_lv1: int
    unopened_lv1: int
    r4_weight: int

    @property
    def unopened_total(self) -> int:
        return self.unopened_lv6 + self.unopened_lv1

    @property
    def total_remaining_gain(self) -> int:
        return self.rem_lv6_gap + self.unopened_lv1


def compute_role_progress(state: CanonicalRunState) -> tuple[RoleProgress, RoleProgress, RoleProgress]:
    """Compute exact public per-role R4 weights, unopened targets, and remaining Lv.6 gaps."""
    out: list[RoleProgress] = []
    targets = state.role_preset_targets
    for role, tau, mult in ((0, 6, 4), (1, 5, 3), (2, 5, 3)):
        num_lv6_t, num_lv1_t = targets[role] if role < len(targets) else (4, 0)
        cards_r = [
            c for c in state.potentials.values()
            if (not c.is_special) and c.role_slot == role and c.current_level >= 1
        ]
        c_r = len(cards_r)
        opened_6 = sum(1 for c in cards_r if c.target_level >= 6)
        levels_6 = sum(min(6, c.current_level) for c in cards_r if c.target_level >= 6)
        opened_1 = sum(1 for c in cards_r if c.target_level == 1)

        d_r = min(4, max(0, tau - c_r))
        w_r = mult * max(1, min(100, 30 * d_r - 10))
        out.append(
            RoleProgress(
                role_slot=role,
                tau=tau,
                owned_count=c_r,
                opened_lv6=opened_6,
                unopened_lv6=max(0, num_lv6_t - opened_6),
                rem_lv6_gap=max(0, num_lv6_t * 6 - levels_6),
                opened_lv1=opened_1,
                unopened_lv1=max(0, num_lv1_t - opened_1),
                r4_weight=w_r,
            )
        )
    return (out[0], out[1], out[2])


def estimate_role_draw_expected_u(
    rp: RoleProgress,
    *,
    miracle_h: int,
    floor: int,
) -> float:
    """Analytical expected effective ΔU from a 3-card normal draw landing on ``rp``."""
    if rp.total_remaining_gain <= 0:
        return 0.0
    h_left = max(0, 10 - miracle_h)
    new_span = 2.35 if h_left > 0 else 1.51

    c = rp.owned_count
    if c <= 1:
        q = 0.0
    elif c <= 3:
        q = 0.51
    elif c < rp.tau:
        q = 0.75
    else:
        q = 1.0

    # Expected value from existing unfinished Lv.6 cores vs new unopened targets
    # Approximate hit probability across 3 offered slots
    unmaxed_lv6_est = min(rp.opened_lv6, (rp.rem_lv6_gap + 2) // 3)
    rem_pool = max(1, 12 - c)
    p_new_lv6 = rp.unopened_lv6 / rem_pool
    p_new_lv1 = rp.unopened_lv1 / rem_pool

    # Probability at least one of ~3*(1-q) new slots hits a new Lv.6 or Lv.1 target
    exp_new_slots = 3.0 * (1.0 - q) if unmaxed_lv6_est > 0 else 3.0
    hit_new_lv6 = 1.0 - max(0.0, 1.0 - p_new_lv6) ** exp_new_slots
    hit_new_lv1 = (1.0 - hit_new_lv6) * (1.0 - max(0.0, 1.0 - p_new_lv1) ** exp_new_slots)

    # Probability at least one old slot hits an unmaxed Lv.6 core
    if unmaxed_lv6_est > 0 and c > 0:
        p_old_core = min(1.0, unmaxed_lv6_est / max(1, c))
        exp_old_slots = 3.0 - exp_new_slots
        hit_old_lv6 = 1.0 - max(0.0, 1.0 - p_old_core) ** max(0.5, exp_old_slots)
    else:
        hit_old_lv6 = 0.0

    val_new_lv6 = min(float(rp.rem_lv6_gap), new_span) + 0.35
    val_old_lv6 = 1.0
    val_new_lv1 = 1.25 if floor >= 12 else 0.75

    # Best-of-3 page takes max over new core opening vs old core upgrade
    return max(
        hit_new_lv6 * val_new_lv6 + (1.0 - hit_new_lv6) * (hit_old_lv6 * val_old_lv6 + hit_new_lv1 * val_new_lv1),
        hit_old_lv6 * val_old_lv6,
    )


def estimate_party_draw_expected_u(
    roles: tuple[RoleProgress, RoleProgress, RoleProgress],
    *,
    miracle_h: int,
    floor: int,
) -> float:
    w_sum = sum(r.r4_weight for r in roles)
    if w_sum <= 0:
        return 0.0
    return sum(
        (r.r4_weight / w_sum) * estimate_role_draw_expected_u(r, miracle_h=miracle_h, floor=floor)
        for r in roles
    )


def estimate_enhancer_pull_expected_u(state: CanonicalRunState) -> tuple[float, float]:
    """Exact hypergeometric expected (delta_effective_u, raw_build_score) for 1 enhancer pull."""
    p2 = state.enhance_belief.expected_plus2_prob()
    exp_delta = 1.0 + p2
    if not state.potentials:
        return 0.85 * exp_delta, exp_delta * 60.0

    eligible = [
        c for c in state.potentials.values()
        if (not c.is_special) and 1 <= c.current_level < 6
    ]
    if not eligible:
        return 0.0, 0.0

    # Strict non-edit convention: ONLY target_level > current_level cards yield effective gain!
    # Cards with target_level == 1 at current_level >= 1 yield 0 effective gain.
    want_2 = [c for c in eligible if c.target_level - c.current_level >= 2]
    want_1 = [c for c in eligible if c.target_level - c.current_level == 1]
    m = len(eligible)

    def _prob_any(k: int) -> float:
        if k <= 0:
            return 0.0
        if m <= 3 or (m - k) < 3:
            return 1.0
        non = m - k
        return 1.0 - (non * (non - 1) * (non - 2)) / (m * (m - 1) * (m - 2))

    p_any_want = _prob_any(len(want_2) + len(want_1))
    p_any_want2 = _prob_any(len(want_2))
    # On a +2 proc, we gain 2 iff at least one card with gap >= 2 appears; else 1 if gap == 1 appears
    exp_u = (1.0 - p2) * p_any_want * 1.0 + p2 * (p_any_want2 * 2.0 + (p_any_want - p_any_want2) * 1.0)
    return exp_u, exp_delta * 60.0


class AweiFormulaPolicy:
    """White-box implementation of UP主阿维《刷记录焚绝》+ 877 active slot-blocking."""

    def __init__(
        self,
        *,
        enable_877_block: bool = True,
        god_roll_abort: bool = False,
        early_exit: EarlyExitConfig | None = None,
        objective: ObjectiveConfig | None = None,
        policy_id: str | None = None,
    ) -> None:
        self.enable_877_block = enable_877_block
        self.god_roll_abort = god_roll_abort
        if early_exit is not None:
            self.early_exit = early_exit
        elif god_roll_abort:
            self.early_exit = EarlyExitConfig(
                enabled=True,
                exit_on_105_fail=True,
                min_f5_effective_grabs=5,
                min_f12_effective_grabs=24,
            )
        else:
            self.early_exit = EarlyExitConfig(enabled=False)
        self.obj = objective or ObjectiveConfig(w_effective_u=1.35, w_concerto_l=0.65, w_build_score=0.04)
        self.policy_id = policy_id or (
            f"awei_877{'_abort' if self.early_exit.enabled else ''}"
            if enable_877_block
            else f"awei_no877{'_abort' if self.early_exit.enabled else ''}"
        )

    def _coin_shadow_price(self, state: CanonicalRunState, *, is_terminal: bool) -> float:
        """Marginal value of 1 coin in effective-grab equivalents."""
        if is_terminal:
            return 0.0
        coins = state.coins.value_or(400)
        roles = compute_role_progress(state)
        rem_gain = sum(r.total_remaining_gain for r in roles)
        if rem_gain <= 0:
            return 0.0015

        if state.floor <= 5:
            base = 0.0086
        elif state.floor <= 12:
            base = 0.0086
        elif state.floor <= 19:
            base = 0.0064
        else:
            base = 0.0035

        if coins >= 2000:
            base *= 0.72
        elif coins >= 1300:
            base *= 0.84
        elif coins < 320:
            base *= 1.25
        return base

    def _projected_terminal_score(self, state: CanonicalRunState) -> float:
        """Balanced 35th-percentile terminal BuildScore projection scaled by team max_native capacity."""
        cur = float(state.build_score())
        if state.shop_ordinal == 0 and state.floor < 5:
            rem_notes, rem_pots_pts = 104.0, 1920.0
        elif state.floor <= 5:
            rem_notes, rem_pots_pts = 90.0, 1680.0
        elif state.floor <= 12:
            rem_notes, rem_pots_pts = 49.0, 930.0
        elif state.floor <= 19:
            rem_notes, rem_pots_pts = 12.0, 260.0
        else:
            rem_notes, rem_pots_pts = 0.0, 0.0
        if state.role_preset_targets:
            max_nat = 6 + sum(6 * lv6 + lv1 for lv6, lv1 in state.role_preset_targets)
            pot_scale = min(1.15, max(0.60, float(max_nat) / 81.0))
            rem_pots_pts *= pot_scale
        return cur + rem_notes * 15.0 + rem_pots_pts

    def _note_evaluation(
        self,
        state: CanonicalRunState,
        note_id: int,
        count: int,
    ) -> tuple[float, float, int]:
        """Return (delta_concerto_progress, raw_build_score_gain, deficit_covered)."""
        raw_score = count * 15.0
        if not state.concerto_goals or count <= 0:
            return 0.0, raw_score, 0

        base_notes = {nid: obs.value_or(0) for nid, obs in state.notes.items()}
        sim_notes = dict(base_notes)
        sim_notes[note_id] = sim_notes.get(note_id, 0) + count

        exact_l_gain = 0.0
        bottleneck_progress = 0.0
        max_needed_for_nid = 0
        # Obtainable note IDs in this tower (all keys present in state.notes; element notes >= 90018 absent from state.notes never drop)
        obtainable_notes = set(base_notes.keys())
        has_element_obs = any(nid >= 90018 for nid in obtainable_notes)

        def _tier_reachable(req_map: dict[int, int]) -> bool:
            if not has_element_obs:
                return True
            for req_nid, req_cnt in req_map.items():
                if req_cnt > 0 and req_nid >= 90018 and req_nid not in obtainable_notes:
                    return False
            return True

        for goal in state.concerto_goals:
            before_l = GameCatalog.recompute_concerto_level(goal, base_notes)
            after_l = GameCatalog.recompute_concerto_level(goal, sim_notes)
            exact_l_gain += max(0, after_l - before_l)
            if goal.thresholds_by_level:
                # Only count max_needed_for_nid across reachable tiers (prune dead off-element concertos!)
                for tier_req in goal.thresholds_by_level:
                    if _tier_reachable(tier_req):
                        t_req = tier_req.get(note_id, 0)
                        if t_req > max_needed_for_nid:
                            max_needed_for_nid = t_req
            if after_l < len(goal.thresholds_by_level):
                req = goal.thresholds_by_level[after_l]
                if note_id in req and _tier_reachable(req):
                    cur = base_notes.get(note_id, 0)
                    need = req[note_id]
                    if cur < need:
                        useful = min(count, need - cur)
                        tot_def = sum(max(0, r - base_notes.get(nid, 0)) for nid, r in req.items())
                        # Near-threshold concerto focus (v4.0 Rust Pareto): concentrate dispersed budgets on tiers <= 15 notes away
                        w_prog = 1.30 if tot_def <= 15 else 0.75
                        bottleneck_progress += (useful / max(10.0, float(tot_def))) * w_prog

        cur_nid = base_notes.get(note_id, 0)
        deficit_covered = max(0, min(count, max_needed_for_nid - cur_nid))
        return exact_l_gain + bottleneck_progress, raw_score + exact_l_gain * 120.0, deficit_covered

    def _check_early_exit(self, ctx: DecisionContext) -> PolicyDecision | None:
        if not self.early_exit.enabled:
            return None
        st = ctx.state
        if self.early_exit.exit_on_105_fail and st.gamble_105_failed:
            act = DomainAction(ActionType.GIVE_UP_RUN)
            return PolicyDecision(
                act,
                (ActionScoreBreakdown(act, 9999.0, reason="阿维冲顶早退：650赌局失败直接重开"),),
                self.policy_id,
            )
        native_grabs = st.special_count + st.effective_potential_u()
        if (
            self.early_exit.min_f5_effective_grabs > 0
            and ctx.kind == DecisionKind.SHOP_ENTRY
            and st.shop_ordinal == 1
            and not st.shop_shelf_visited_this_floor
            and native_grabs < self.early_exit.min_f5_effective_grabs
        ):
            act = DomainAction(ActionType.GIVE_UP_RUN)
            return PolicyDecision(
                act,
                (ActionScoreBreakdown(act, 9999.0, reason=f"阿维冲顶早退：F5开局有效潜能({native_grabs})不足{self.early_exit.min_f5_effective_grabs}"),),
                self.policy_id,
            )
        if (
            self.early_exit.min_f12_effective_grabs > 0
            and ctx.kind == DecisionKind.SHOP_ENTRY
            and st.shop_ordinal == 2
            and not st.shop_shelf_visited_this_floor
            and native_grabs < self.early_exit.min_f12_effective_grabs
        ):
            act = DomainAction(ActionType.GIVE_UP_RUN)
            return PolicyDecision(
                act,
                (ActionScoreBreakdown(act, 9999.0, reason=f"阿维冲顶早退：F12有效潜能({native_grabs})未达标"),),
                self.policy_id,
            )
        if (
            self.early_exit.min_f12_coins > 0
            and st.floor == 12
            and st.coins.is_known
            and (st.coins.value or 0) < self.early_exit.min_f12_coins
        ):
            act = DomainAction(ActionType.GIVE_UP_RUN)
            return PolicyDecision(
                act,
                (ActionScoreBreakdown(act, 9999.0, reason="阿维冲顶早退：F12金币低于检查点"),),
                self.policy_id,
            )
        return None

    def decide(self, ctx: DecisionContext) -> PolicyDecision:
        if ctx.kind == DecisionKind.SETTLEMENT:
            return self._decide_settlement(ctx)
        early = self._check_early_exit(ctx)
        if early is not None:
            return early
        if ctx.kind == DecisionKind.POTENTIAL_PICK:
            return self._decide_potential(ctx)
        if ctx.kind == DecisionKind.SHOP_ENTRY:
            return self._decide_shop_entry(ctx)
        if ctx.kind == DecisionKind.SHOP_SHELF:
            return self._decide_shop_shelf(ctx)
        if ctx.kind == DecisionKind.ENHANCER_PICK:
            return self._decide_enhancer(ctx)
        if ctx.kind == DecisionKind.NPC_EVENT:
            return self._decide_event(ctx)
        act = ctx.legal_actions[0]
        return PolicyDecision(act, (ActionScoreBreakdown(act, 0.0, reason="fallback"),), self.policy_id)

    @staticmethod
    def _r4_weight_for(role_slot: int, owned_count: int) -> int:
        tau = 6 if role_slot == 0 else 5
        mult = 4 if role_slot == 0 else 3
        d_r = min(4, max(0, tau - owned_count))
        return mult * max(1, min(100, 30 * d_r - 10))

    @staticmethod
    def _enhancer_dilution_cost(state: CanonicalRunState) -> float:
        """Exact hypergeometric enhancer-pool dilution cost of adding +1 unmaxed filler card."""
        if not state.potentials:
            return 0.0
        uc = sum(
            1
            for c in state.potentials.values()
            if (not c.is_special) and c.target_level >= 6 and 1 <= c.current_level < 6
        )
        if uc <= 0:
            return 0.0
        uo = sum(
            1
            for c in state.potentials.values()
            if (not c.is_special) and c.target_level < 6 and 1 <= c.current_level < 6
        )

        def _miss_prob(u_c: int, u_o: int) -> float:
            tot = u_c + u_o
            if tot <= 3:
                return 0.0 if u_c > 0 else 1.0
            if u_o < 3:
                return 0.0
            return (u_o * (u_o - 1) * (u_o - 2)) / float(tot * (tot - 1) * (tot - 2))

        rem_enh = (
            7.5 if state.floor <= 5
            else (5.5 if state.floor <= 12 else (3.5 if state.floor <= 19 else 0.0))
        )
        if rem_enh <= 0.0:
            return 0.0
        p_miss_0 = _miss_prob(uc, uo)
        p_miss_1 = _miss_prob(uc, uo + 1)
        conc_delta = ((uo + 1) / float(max(3, uc + uo + 1))) - (uo / float(max(3, uc + uo)))
        return rem_enh * ((p_miss_1 - p_miss_0) + 0.14 * conc_delta) * 1.25

    def _score_877_block(
        self,
        card: PotentialCardView,
        roles: tuple[RoleProgress, RoleProgress, RoleProgress],
        state: CanonicalRunState,
    ) -> float:
        """Generalized multi-step 877 active pool-sealing value for ``owned_count < tau``.

        广义连续多步 877 封池模型：当某角色自身必抓核心/机制牌已全部开齐且 ``owned_count < tau``
        （不仅限于 ``tau - 1`` 如风队杏子 4/5，也涵盖单核光队火垂 2/5、缇莉娅 1/5 及双核副手 3/5），
        而队友仍有未开核心或高额升级缺口时，精确权衡「推向 tau 权重断崖 (60->3/80->4) 给缺牌队友
        灌抽牌的多步均摊收益」vs「对强化机池的稀释代价」，且严禁用 +3 保底去开封池杂牌！
        """
        if not self.enable_877_block:
            return 0.0
        if card.current_level != 0 or card.target_level != 0 or card.role_slot not in (0, 1, 2):
            return 0.0

        rp = roles[card.role_slot]
        steps_to_seal = rp.tau - rp.owned_count
        # Role r must have ALL its Lv.6 and Lv.1 targets already opened and still sit below tau
        if rp.unopened_total > 0 or steps_to_seal <= 0:
            return 0.0

        # Hard rule: NEVER burn a global 0->3 miracle_h charge on a filler card while Lv.6 cores remain unopened!
        h_val = state.miracle_h.value_or(0)
        tot_unop_lv6 = sum(r.unopened_lv6 for r in roles)
        if h_val < 10 and card.after_level >= 3 and tot_unop_lv6 > 0:
            return 0.0

        others = [r for r in roles if r.role_slot != rp.role_slot]
        other_unopened = sum(r.unopened_total for r in others)
        other_lv6_gap = sum(r.rem_lv6_gap for r in others)
        if other_unopened == 0 and other_lv6_gap <= 4:
            return 0.0

        # Self-starvation guard: final step (tau-1 -> tau) collapses weight 20x so require small self gap;
        # earlier steps (owned <= tau-2) still leave w_r >= 60 so allow slightly larger self gap.
        late = state.floor >= 12
        if steps_to_seal == 1:
            max_self_gap = 6 if (late and other_unopened > 0) else 3
        else:
            max_self_gap = 9 if late else 6
        if rp.rem_lv6_gap > max_self_gap:
            return 0.0

        # Exact multi-step R4 draw-routing gain toward non-sealable needy teammates (always bounded in [0, 1])
        w_now = sum(r.r4_weight for r in roles)
        sealable_slots: set[int] = set()
        k_tot = 0
        for r in roles:
            s_rem = r.tau - r.owned_count
            if r.unopened_total == 0 and s_rem > 0:
                mg = (6 if (late and other_unopened > 0) else 3) if s_rem == 1 else (9 if late else 6)
                if r.rem_lv6_gap <= mg:
                    sealable_slots.add(r.role_slot)
                    k_tot += s_rem
        k_tot = max(steps_to_seal, k_tot)

        # Teammates we are routing draws TO (not simultaneously sealing)
        needy_targets = [
            o for o in others
            if o.total_remaining_gain > 0 and o.role_slot not in sealable_slots
        ]
        if not needy_targets:
            needy_targets = [o for o in others if o.total_remaining_gain > 0]
        w_needy = sum(o.r4_weight for o in needy_targets)
        if w_now <= 0 or w_needy <= 0:
            return 0.0
        p_needy_now = w_needy / float(w_now)

        w_r_next = self._r4_weight_for(rp.role_slot, rp.owned_count + 1)
        p_needy_next = w_needy / float(max(1, w_now - rp.r4_weight + w_r_next))

        w_needy_sealed = sum(
            self._r4_weight_for(o.role_slot, o.tau) if o.role_slot in sealable_slots else o.r4_weight
            for o in needy_targets
        )
        w_sealed = sum(
            self._r4_weight_for(r.role_slot, r.tau) if r.role_slot in sealable_slots else r.r4_weight
            for r in roles
        )
        p_needy_sealed = w_needy_sealed / float(max(1, w_sealed))

        delta_p_step = max(
            0.0,
            p_needy_next - p_needy_now,
            (p_needy_sealed - p_needy_now) / float(k_tot),
        )
        rem_draws_est = max(1.0, (21 - state.floor) * 0.75 + (2.5 if state.shop_ordinal < 4 else 1.2))
        extra_needy_draws = delta_p_step * rem_draws_est
        urgency = min(2.5, 0.90 * other_unopened + 0.05 * other_lv6_gap)

        # Hypercarry trap multiplier: if a needy teammate is ALREADY at or above tau (w=4/3), sealing is existential!
        teammate_at_cap = any(
            o.owned_count >= o.tau and (o.unopened_total > 0 or o.rem_lv6_gap >= 8)
            for o in others
        )
        trap_mult = 1.25 if teammate_at_cap else 1.0

        if steps_to_seal == 1:
            gross = min(3.10, (1.45 + 0.08 * rem_draws_est * urgency + 1.35 * extra_needy_draws) * trap_mult)
        else:
            gross = min(2.85, (1.15 + 0.05 * rem_draws_est * min(2.0, urgency) + 1.55 * extra_needy_draws) * trap_mult)

        dilute_cost = self._enhancer_dilution_cost(state) * (0.45 if steps_to_seal == 1 else 1.0)
        block_val = gross - dilute_cost
        if card.after_level == 2:
            block_val += 0.06  # Extra 60 BuildScore + 1 raw grab without burning miracle_h!
        return max(0.0, block_val)

    def _decide_potential(self, ctx: DecisionContext) -> PolicyDecision:
        cards: tuple[PotentialCardView, ...] = ctx.menu
        st = ctx.state
        roles = compute_role_progress(st)
        lam = self._coin_shadow_price(st, is_terminal=ctx.is_terminal_shop)
        coins = st.coins.value_or(0)
        h_val = st.miracle_h.value_or(0)
        h_left = max(0, 10 - h_val)
        proj_score = self._projected_terminal_score(st)
        rainbow_need_w = 0.07 if proj_score < 9050.0 else 0.02

        scored: list[ActionScoreBreakdown] = []
        for card in cards:
            if card.is_special:
                ev = 200.0 if card.is_recommended else 15.0
                scored.append(
                    ActionScoreBreakdown(
                        action=DomainAction(ActionType.PICK_POTENTIAL, card.slot_index),
                        total_ev=ev,
                        delta_effective_u=1.0 if card.is_recommended else 0.0,
                        delta_build_score=180.0,
                        reason="核心粉牌必抓" if card.is_recommended else "备选粉牌",
                    )
                )
                continue

            du = float(card.effective_gain)
            raw_pts = float(max(0, card.after_level - card.current_level) * 60)
            rp = roles[card.role_slot] if card.role_slot in (0, 1, 2) else roles[0]
            bonus = 0.0
            reason_tag = ""

            if card.target_level >= 6 and du > 0:
                if card.current_level == 0:
                    # Opening an unopened Lv.6 core is top priority!
                    open_b = 0.90 if st.floor < 12 else 1.75
                    # Bonus if opening this core also naturally hits tau (natural 877 cap!)
                    if rp.unopened_total == 1 and rp.owned_count == rp.tau - 1:
                        open_b += 0.35
                    bonus += open_b
                    reason_tag = "开Lv6主核"
                elif card.after_level >= 6:
                    # "5级牌单独看见了就点满，别让它卡位置" -> shrinks owned_eligible & enh_eligible!
                    bonus += 0.28
                    # 1:1 parity with live ceiling_core: 3-slot padding unlock when c_r >= tau and unopened targets remain!
                    if rp.owned_count >= rp.tau and rp.unopened_total > 0:
                        u_r = sum(
                            1
                            for pc in st.potentials.values()
                            if (not pc.is_special) and pc.role_slot == rp.role_slot and 1 <= pc.current_level < 6
                        )
                        if u_r >= 3 and (u_r - 1) < 3:
                            bonus += 1.65
                        elif u_r == 4:
                            bonus += 0.65
                        elif u_r >= 1 and (u_r - 1) < 3:
                            bonus += 0.45
                    reason_tag = "点满6级清池"
                else:
                    bonus += 0.08
                    # 3-slot padding rush (1:1 parity with live ceiling_core): once an over-cap role
                    # approaches/hits tau with unopened targets and u_r >= 3, rush highest-level cores to Lv.6!
                    if (
                        rp.unopened_total > 0
                        and (rp.owned_count + rp.unopened_total) > rp.tau
                        and rp.owned_count >= rp.tau - 1
                    ):
                        u_r_p = sum(
                            1
                            for pc in st.potentials.values()
                            if (not pc.is_special) and pc.role_slot == rp.role_slot and 1 <= pc.current_level < 6
                        )
                        if u_r_p >= 3:
                            bonus += 0.18 * float(card.current_level)
                    reason_tag = "升Lv6主核"
                if card.role_slot == 0:
                    bonus += 0.06
                if card.is_rare:
                    bonus += 0.04

            elif card.target_level == 1:
                if card.current_level == 0 and du > 0:
                    # Unopened Lv.1 mechanism card ("一级牌是一定都得有一张的，基本都是机制牌")!
                    # Slot-lock pressure: if unopened mandatory targets exceed remaining free slots before tau,
                    # deferring risks locking the role at q=1.0 -> boost urgency immediately (except burning +3)!
                    tot_unop_lv6 = sum(r.unopened_lv6 for r in roles)
                    burning_p3 = (h_left > 0 and card.after_level >= 3 and tot_unop_lv6 > 0)
                    free_slots = max(0, rp.tau - rp.owned_count)
                    slot_locked = rp.unopened_total > free_slots
                    if st.floor < 12:
                        urg = -0.35 if (h_left >= 3 and card.after_level >= 3 and rp.unopened_lv6 > 0) else -0.10
                        reason_tag = "早层机制牌顺带开/让位主核"
                    elif st.floor < 16:
                        if slot_locked and not burning_p3:
                            urg = 1.25
                            reason_tag = "防锁池必开1级机制牌"
                        elif rp.unopened_lv6 == 0 or rp.unopened_lv1 >= 2:
                            urg = 0.75 if rp.unopened_lv1 >= 2 else 0.55
                            reason_tag = "中层补1级机制牌"
                        else:
                            urg = 0.02
                            reason_tag = "中层补1级机制牌"
                        if burning_p3:
                            urg -= 0.25
                    else:
                        urg = 2.20 if st.floor < 19 else 3.80
                        if rp.unopened_total == 1 and rp.owned_count == rp.tau - 1:
                            urg += 0.50
                        reason_tag = "后层必锁缺失机制牌"
                    bonus += urg
                else:
                    # Already opened Lv.1 mechanism card: STRICTLY DO NOT UPGRADE!
                    bonus -= 0.35
                    reason_tag = "已有机制牌严禁升级"

            elif 2 <= card.target_level <= 5:
                # Partial-level target card (e.g. real Water team 薇洛 target=3):
                # Never hard slot-lock unopened mandatory targets or beat same-screen Lv.6 cores / burn +3!
                if du > 0:
                    if card.current_level == 0:
                        free_after = rp.tau - (rp.owned_count + 1)
                        if rp.unopened_total > 0 and free_after < rp.unopened_total:
                            bonus -= 4.00
                            reason_tag = f"次选Lv{card.target_level}防硬锁池"
                        elif rp.unopened_lv6 > 0:
                            bonus -= 1.20
                            if h_left > 0 and card.after_level >= 3:
                                bonus -= 0.85
                            reason_tag = f"次选Lv{card.target_level}让位未开主核"
                        else:
                            bonus += 0.20
                            reason_tag = f"预设次选Lv{card.target_level}目标"
                    else:
                        bonus += 0.10
                        reason_tag = f"预设次选Lv{card.target_level}补级"
                else:
                    bonus -= 0.25
                    reason_tag = "预设次选已达标"

            else:
                # Non-target card (target_level == 0)
                block_v = self._score_877_block(card, roles, st)
                if block_v > 0:
                    bonus += block_v
                    w_next = self._r4_weight_for(rp.role_slot, rp.owned_count + 1)
                    reason_tag = f"877主动卡位({rp.owned_count}->{rp.owned_count + 1}/{rp.tau}, 权重{rp.r4_weight}->{w_next})"
                elif card.current_level >= 1:
                    # Avoid upgrading an already-held filler card unless it clears 5->6 out of enh_eligible
                    bonus += 0.05 if card.after_level >= 6 else -0.15
                    reason_tag = "无关旧牌"
                else:
                    # Taking an unwanted new card pollutes owned_eligible and enh_eligible!
                    bonus -= 0.45
                    reason_tag = "无关新牌污染池"

            ev = self.obj.w_effective_u * du + bonus + rainbow_need_w * (raw_pts / 60.0)
            scored.append(
                ActionScoreBreakdown(
                    action=DomainAction(ActionType.PICK_POTENTIAL, card.slot_index),
                    total_ev=ev,
                    delta_effective_u=du,
                    delta_build_score=raw_pts,
                    reason=f"{card.raw_name}({card.current_level}->{card.after_level}) ΔU={du:.0f} [{reason_tag}]",
                )
            )

        best_card = max(scored, key=lambda x: x.total_ev)
        reroll_act = DomainAction(ActionType.REROLL_POTENTIAL)
        if reroll_act in ctx.legal_actions and coins >= ctx.reroll_cost:
            # Determine whether this draw appears role-bound (all 3 cards share role_slot on drink_main/support event)
            # On regular party draw, rerolling re-draws across the party; on drink_main, stays on role 0.
            exp_party_u = estimate_party_draw_expected_u(roles, miracle_h=h_val, floor=st.floor)
            rem_unopened = sum(r.unopened_total for r in roles)
            open_bonus_ev = 0.55 if (rem_unopened > 0 and st.floor >= 12) else (0.30 if rem_unopened > 0 else 0.0)
            reroll_gross = self.obj.w_effective_u * exp_party_u + open_bonus_ev
            reroll_ev = reroll_gross - ctx.reroll_cost * lam

            # Case 1: Zero effective gain on screen (and no high-value 877 block beating reroll_ev)
            best_raw_card = cards[best_card.action.slot_index or 0]
            is_new_opening = (best_raw_card.current_level == 0 and best_raw_card.target_level > 0)
            should_reroll = (best_card.delta_effective_u <= 0.0) and (reroll_ev > best_card.total_ev)
            # Case 2 (v7.0 Rust Pareto, extended 1~12F):
            # 1~12F (+3 pity pool active) with coins>=240 & unopened Lv.6: reroll 0->1 core open or +1 upgrade (to <=4) to fish for 0->2/0->3!
            early_fish_reroll = (
                st.floor <= 12
                and ctx.reroll_count < 2
                and coins >= 240
                and sum(r.unopened_lv6 for r in roles) > 0
                and h_left > 0
                and (
                    (best_raw_card.current_level == 0 and best_raw_card.after_level == 1 and best_raw_card.target_level >= 6)
                    or (
                        best_raw_card.current_level >= 1
                        and (best_raw_card.after_level - best_raw_card.current_level) == 1
                        and best_raw_card.after_level <= 4
                        and best_card.delta_effective_u > 0.0
                    )
                )
            )
            if early_fish_reroll:
                should_reroll = True
                reroll_ev = max(reroll_ev, best_card.total_ev + 0.35)

            if should_reroll:
                scored.append(
                    ActionScoreBreakdown(
                        action=reroll_act,
                        total_ev=reroll_ev,
                        future_ev=reroll_gross,
                        coin_delta=-ctx.reroll_cost,
                        reason=f"40币刷新找高跨度/缺口核 (E[ΔU]={exp_party_u:.2f}, 净EV={reroll_ev:.2f})",
                    )
                )

        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _solve_20f_terminal_plan(
        self,
        state: CanonicalRunState,
        shelf: tuple[ShopGoodView, ...],
    ) -> tuple[tuple[int, ...], int, float]:
        """20F exact subset planner using state-accurate R4 drink EV + Rainbow >= 9000 constraint."""
        coins = state.coins.value_or(0)
        avail = [g for g in shelf if not g.sold_out]
        n = len(avail)
        roles = compute_role_progress(state)
        h_val = state.miracle_h.value_or(0)

        ev_main_u = estimate_role_draw_expected_u(roles[0], miracle_h=h_val, floor=20)
        ev_rand_u = estimate_party_draw_expected_u(roles, miracle_h=h_val, floor=20)
        enh_u, enh_raw = estimate_enhancer_pull_expected_u(state)
        base_score = float(state.build_score())
        base_notes = {nid: obs.value_or(0) for nid, obs in state.notes.items()}
        base_conc_l = state.active_concerto_levels()

        tiers = (60, 120, 180, 260, 340, 540, 740)
        enh_costs: list[int] = [0]
        enh_vals: list[tuple[float, float]] = [(0.0, 0.0)]
        if enh_raw > 0:
            free_av = state.enhancer_free_available
            p_idx = state.enhancer_paid_index
            cc, cu, cr = 0, 0.0, 0.0
            rem_cap = float(sum(r.rem_lv6_gap for r in roles))
            for i in range(7):
                sc = 0 if free_av else tiers[min(p_idx, len(tiers) - 1)]
                if free_av:
                    free_av = False
                else:
                    p_idx += 1
                if cc + sc > coins:
                    break
                cc += sc
                decay = 0.94 ** i
                cu = min(rem_cap, cu + enh_u * decay)
                cr += enh_raw * decay
                enh_costs.append(cc)
                enh_vals.append((cu, cr))

        best_slots: tuple[int, ...] = ()
        best_enh = 0
        best_val = -1e9
        best_cost = 0
        rem_all_cap = float(sum(r.rem_lv6_gap + r.unopened_lv1 for r in roles))
        restocks_left = state.shop_restocks_left.value_or(0)

        for mask in range(1 << n):
            cost = 0
            du = 0.0
            draw_raw = 0.0
            note_adds: dict[int, int] = {}
            note_raw = 0.0
            slots: list[int] = []
            n_drinks = 0
            ok = True
            for i in range(n):
                if not (mask & (1 << i)):
                    continue
                g = avail[i]
                cost += g.price
                if cost > coins:
                    ok = False
                    break
                slots.append(g.slot_index)
                if g.kind == "drink_main":
                    du += ev_main_u
                    draw_raw += (1.5 if ev_main_u > 0 else 0.6) * 60.0
                    n_drinks += 1
                elif g.kind == "drink_random":
                    du += ev_rand_u
                    draw_raw += (1.4 if ev_rand_u > 0 else 0.6) * 60.0
                    n_drinks += 1
                elif g.note_id is not None:
                    note_adds[g.note_id] = note_adds.get(g.note_id, 0) + g.note_count
                    note_raw += g.note_count * 15.0
            if not ok:
                continue

            if note_adds and state.concerto_goals:
                sim_n = dict(base_notes)
                for nid, add in note_adds.items():
                    sim_n[nid] = sim_n.get(nid, 0) + add
                new_l = sum(GameCatalog.recompute_concerto_level(goal, sim_n) for goal in state.concerto_goals)
                dl = float(max(0, new_l - base_conc_l))
            else:
                dl = 0.0

            rem = coins - cost
            e_idx = 0
            for idx_e, ec in enumerate(enh_costs):
                if ec <= rem:
                    e_idx = idx_e
                else:
                    break
            eu, er = enh_vals[e_idx]
            tot_u = du + eu
            tot_raw = draw_raw + note_raw + dl * 120.0 + er
            est_final_score = base_score + tot_raw

            # v9.0 (H1+H3): Tight variance-aware Rainbow cliff + gated Page 1 restock option value
            # (1:1 parity with Rust policy.rs f20_flags=5):
            var_pulls = float(n_drinks) + 0.5 * float(e_idx)
            sigma = max(20.0, 32.0 * math.sqrt(var_pulls))
            z = max(-12.0, min(12.0, (est_final_score - 9000.0) / sigma))
            prob_r9 = 1.0 / (1.0 + math.exp(-z))
            rainbow_bonus = 8.0 * prob_r9 + min(0.0, est_final_score - 9000.0) * 0.006
            restock_opt = 0.0
            if restocks_left > 0 and rem >= 260 and est_final_score >= 9040.0 and (rem_all_cap - tot_u) > 1.0:
                spare = float(max(0, rem - enh_costs[e_idx] - 100))
                restock_opt = min(4.0, spare / 100.0) * 0.45

            val = self.obj.w_effective_u * tot_u + self.obj.w_concerto_l * dl + 0.025 * (tot_raw / 60.0) + rainbow_bonus + restock_opt
            tot_cost = cost + enh_costs[e_idx]
            if val > best_val + 1e-9 or (abs(val - best_val) <= 1e-9 and tot_cost < best_cost):
                best_val = val
                best_slots = tuple(slots)
                best_enh = e_idx
                best_cost = tot_cost

        return best_slots, best_enh, best_val

    def _decide_shop_entry(self, ctx: DecisionContext) -> PolicyDecision:
        st = ctx.state
        enh_cost = int(ctx.menu.get("enhancer_cost", 9999))
        can_enh = bool(ctx.menu.get("can_enhance", False))
        visited = st.shop_shelf_visited_this_floor
        coins = st.coins.value_or(0)
        lam = self._coin_shadow_price(st, is_terminal=ctx.is_terminal_shop)

        if ctx.is_terminal_shop:
            if not visited and DomainAction(ActionType.SHOP_OPEN_SHELF) in ctx.legal_actions:
                act = DomainAction(ActionType.SHOP_OPEN_SHELF)
                return PolicyDecision(act, (ActionScoreBreakdown(act, 20.0, reason="20F先进货架搜刮潜能/短板音符"),), self.policy_id)
            if can_enh and DomainAction(ActionType.SHOP_OPEN_ENHANCER) in ctx.legal_actions:
                enh_u, enh_raw = estimate_enhancer_pull_expected_u(st)
                if enh_u > 0.0 or (st.build_score() < 9000 and enh_raw > 0):
                    act = DomainAction(ActionType.SHOP_OPEN_ENHANCER)
                    return PolicyDecision(
                        act,
                        (ActionScoreBreakdown(act, 10.0, coin_delta=-enh_cost, reason=f"20F终局强化({enh_cost}币, E[ΔU]={enh_u:.2f})"),),
                        self.policy_id,
                    )
            act = DomainAction(ActionType.SHOP_LEAVE)
            return PolicyDecision(act, (ActionScoreBreakdown(act, 0.0, reason="20F毕业收官，离开星塔"),), self.policy_id)

        # Mid-game shop (F5 / F12 / F19): visit shelf FIRST so newly bought drinks/cards enter enhancer pool!
        if not visited and DomainAction(ActionType.SHOP_OPEN_SHELF) in ctx.legal_actions:
            act = DomainAction(ActionType.SHOP_OPEN_SHELF)
            return PolicyDecision(
                act,
                (ActionScoreBreakdown(act, 5.0, reason="先进商店买特饮开新核，再决定是否点强化机"),),
                self.policy_id,
            )

        # 阿维强化机纪律："强化机注意，我们只用到180这一档；F19注意留360给20F强化机吃三次强化"
        scored: list[ActionScoreBreakdown] = []
        if can_enh and DomainAction(ActionType.SHOP_OPEN_ENHANCER) in ctx.legal_actions and enh_cost <= 180:
            enh_u, enh_raw = estimate_enhancer_pull_expected_u(st)
            # On F19 (shop_ordinal == 3), keep >= 360c reserve for 20F (unless free 0c or 60c with very high hit rate)
            f19_reserve_ok = True
            if st.shop_ordinal == 3 and enh_cost >= 120 and (coins - enh_cost) < 260:
                f19_reserve_ok = (enh_u >= 1.25)

            net_enh = self.obj.w_effective_u * enh_u + 0.02 * (enh_raw / 60.0) - enh_cost * lam
            if f19_reserve_ok and (enh_cost == 0 and enh_u > 0.0 or net_enh > 0.12):
                scored.append(
                    ActionScoreBreakdown(
                        action=DomainAction(ActionType.SHOP_OPEN_ENHANCER),
                        total_ev=net_enh + (2.0 if enh_cost == 0 else 0.0),
                        delta_effective_u=enh_u,
                        coin_delta=-enh_cost,
                        reason=f"180档内强化机({enh_cost}币, E[ΔU]={enh_u:.2f}, P+2={st.enhance_belief.expected_plus2_prob():.0%})",
                    )
                )

        leave_act = DomainAction(ActionType.SHOP_LEAVE)
        scored.append(ActionScoreBreakdown(leave_act, 0.0, reason="严守180档纪律，离店继续爬塔"))
        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _decide_shop_shelf(self, ctx: DecisionContext) -> PolicyDecision:
        goods: tuple[ShopGoodView, ...] = ctx.menu
        st = ctx.state
        coins = st.coins.value_or(0)
        restock_act = DomainAction(ActionType.RESTOCK_SHOP)
        can_restock = restock_act in ctx.legal_actions

        roles = compute_role_progress(st)
        h_val = st.miracle_h.value_or(0)
        rem_unopened = sum(r.unopened_total for r in roles)
        rem_lv6_gap = sum(r.rem_lv6_gap for r in roles)

        if ctx.is_terminal_shop:
            buy_slots, enh_pulls, tot_val = self._solve_20f_terminal_plan(st, goods)
            by_slot = {g.slot_index: g for g in goods}
            ranked: list[ActionScoreBreakdown] = []
            if buy_slots:
                ordered = sorted(
                    buy_slots,
                    key=lambda s: (0 if by_slot[s].kind.startswith("drink") else 1, by_slot[s].price),
                )
                g0 = by_slot[ordered[0]]
                ranked.append(
                    ActionScoreBreakdown(
                        action=DomainAction(ActionType.BUY_GOOD, g0.slot_index),
                        total_ev=max(1.0, tot_val),
                        coin_delta=-g0.price,
                        reason=f"20F终局最优买入 {g0.kind}({g0.price}币)",
                    )
                )
            elif can_restock:
                # 阿维20F实战："只要留360给强化机吃三次强化，多余钱刷新抓最后缺的牌"
                enh_reserve = 360 if (rem_lv6_gap >= 3 and st.enhancer_paid_index == 0) else 180
                if (rem_unopened > 0 and coins >= ctx.restock_cost + 200) or (
                    (rem_lv6_gap > 0 or st.build_score() < 9000) and coins >= ctx.restock_cost + 80 + enh_reserve
                ):
                    ranked.append(
                        ActionScoreBreakdown(
                            action=restock_act,
                            total_ev=2.5,
                            coin_delta=-ctx.restock_cost,
                            reason=f"20F预留强化币后100币补货冲缺口(未开={rem_unopened}, 差级={rem_lv6_gap})",
                        )
                    )
            ranked.append(
                ActionScoreBreakdown(
                    action=DomainAction(ActionType.EXIT_SUBMENU),
                    total_ev=0.2 if enh_pulls > 0 else 0.0,
                    reason="20F退出货架去强化/结算",
                )
            )
            ranked.sort(key=lambda x: x.total_ev, reverse=True)
            return PolicyDecision(chosen=ranked[0].action, ranked=tuple(ranked), policy_id=self.policy_id)

        # Mid-game shelf (F5 / F12 / F19)
        lam = self._coin_shadow_price(st, is_terminal=False)
        proj_score = self._projected_terminal_score(st)
        ev_main_u = estimate_role_draw_expected_u(roles[0], miracle_h=h_val, floor=st.floor)
        ev_rand_u = estimate_party_draw_expected_u(roles, miracle_h=h_val, floor=st.floor)
        scored: list[ActionScoreBreakdown] = []

        for g in goods:
            if g.sold_out or coins < g.price:
                continue
            if g.kind == "drink_main":
                f20_res = 1610 if st.shop_ordinal == 2 else (1560 if proj_score < 9150.0 else 1310)
                if g.price >= 200 and (st.shop_ordinal <= 1 or (coins - g.price) < f20_res):
                    continue  # 5F 禁买原价；10F/15F 按实测 +600 路途收益留足 20F 预算后溢出放行原价特饮（彩录未稳时15F多留250保20F音符）
                if roles[0].total_remaining_gain <= 0:
                    continue  # Main role already 100% completed! Never waste coins on main drink!
                open_urg = 0.40 if roles[0].unopened_total > 0 else 0.0
                gross = self.obj.w_effective_u * ev_main_u + open_urg + 0.04
                net = gross - g.price * lam
                if net > 0.04:
                    scored.append(
                        ActionScoreBreakdown(
                            action=DomainAction(ActionType.BUY_GOOD, g.slot_index),
                            total_ev=net,
                            delta_effective_u=ev_main_u,
                            coin_delta=-g.price,
                            reason=f"买主控特饮({g.price}币 {g.discount_tier}折, E[ΔU]={ev_main_u:.2f})",
                        )
                    )
            elif g.kind == "drink_random":
                f20_res = 1610 if st.shop_ordinal == 2 else (1560 if proj_score < 9150.0 else 1310)
                if g.price >= 200 and (st.shop_ordinal <= 1 or (coins - g.price) < f20_res):
                    continue  # 5F 禁买原价；10F/15F 按实测 +600 路途收益留足 20F 预算后溢出放行原价特饮（彩录未稳时15F多留250保20F音符）
                if (rem_unopened + rem_lv6_gap) <= 0:
                    continue
                open_urg = 0.35 if rem_unopened > 0 else 0.0
                gross = self.obj.w_effective_u * ev_rand_u + open_urg + 0.03
                net = gross - g.price * lam
                if net > 0.04:
                    scored.append(
                        ActionScoreBreakdown(
                            action=DomainAction(ActionType.BUY_GOOD, g.slot_index),
                            total_ev=net,
                            delta_effective_u=ev_rand_u,
                            coin_delta=-g.price,
                            reason=f"买随机特饮({g.price}币 {g.discount_tier}折, E[ΔU]={ev_rand_u:.2f})",
                        )
                    )
            elif g.note_id is not None:
                # 阿维铁律："15个音符卖400的商品不能买，太黑了，哪怕8折320都有点小亏！"
                # v4.0 Rust Pareto: 400c full-price 15-note remains banned in normal shops;
                # 320c 8-off 15-note is allowed only when it yields a high multi-tier concerto breakthrough (dl >= 1.8).
                if g.kind == "note_15" and g.price >= 400:
                    continue
                dl, raw, def_cov = self._note_evaluation(st, g.note_id, g.note_count)
                if g.kind == "note_15" and g.price >= 320 and dl < 1.8:
                    continue
                cur_cnt = st.notes.get(g.note_id).value_or(0) if g.note_id in st.notes else 0

                # "音符没满30之前，45的半价音符星币充足的话可以买来稳记录分"
                # 彩录未稳（低总抓队或混色非最优秘纹盘）时，45币半价5音符（+75分/45币=1.67分/币）按缺口平滑加权稳彩！
                if g.price <= 45 and proj_score < 9050.0 and coins >= 360:
                    rainbow_push = min(1.05, 0.48 + max(0.0, 9050.0 - proj_score) / 1000.0)
                elif proj_score < 9100.0 and g.discount_tier == 5:
                    rainbow_push = 0.48
                elif proj_score < 8950.0:
                    rainbow_push = 0.26
                else:
                    rainbow_push = 0.0
                half_note_bonus = 0.30 if (g.price <= 45 and cur_cnt < 30 and (def_cov > 0 or proj_score < 9280.0) and coins >= 420) else 0.0

                # Full-price 90c note_5: only buy if rich (e.g. won 650) AND directly covers concerto deficit, or F19 Rainbow rescue
                if g.discount_tier == 10 and coins < 1100 and not (st.floor >= 19 and proj_score < 9020.0):
                    if def_cov < 3:
                        continue

                gross = self.obj.w_concerto_l * dl + 0.03 * (raw / 60.0) + rainbow_push + half_note_bonus
                net = gross - g.price * lam
                if net > 0.05:
                    scored.append(
                        ActionScoreBreakdown(
                            action=DomainAction(ActionType.BUY_GOOD, g.slot_index),
                            total_ev=net,
                            delta_concerto_l=dl,
                            delta_build_score=raw,
                            coin_delta=-g.price,
                            reason=f"买音符{g.note_id}×{g.note_count}({g.price}币, 补缺={def_cov}, ΔL={dl:.2f})",
                        )
                    )

        # 经 186 万局 Rust Pareto 搜索与 6 队实盘验证（v4.0）：5F/10F 不刷新，15F 余额>=850且尚余2次刷新时允许用1次提前刷新，强制留1次给20F终店
        if (
            not scored
            and can_restock
            and st.shop_ordinal == 3
            and st.shop_restocks_left.value_or(0) >= 2
            and coins >= 850
            and (rem_unopened + rem_lv6_gap) > 0
        ):
            scored.append(
                ActionScoreBreakdown(
                    action=restock_act,
                    total_ev=0.50,
                    coin_delta=-ctx.restock_cost,
                    reason=f"15F余币充裕({coins}>=850)用第1次刷新提前买打折特饮(留1次给20F)",
                )
            )

        scored.append(ActionScoreBreakdown(DomainAction(ActionType.EXIT_SUBMENU), 0.0, reason="货架选购完毕，返回商店主页"))
        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _decide_enhancer(self, ctx: DecisionContext) -> PolicyDecision:
        """阿维强化机防溢出排序：
        - 严禁点已开 1 级机制牌 (ΔU=0)；
        - 尚有额外强化(+2)次数时：尽量不给 4 级牌点 5 级（避免下次 +2 落在 5 级牌溢出浪费 1 级）；
        - 5 级牌看见了优先点满 6 级（移出强化候选池，不再卡位置）！
        """
        cards: tuple[PotentialCardView, ...] = ctx.menu
        charges_left = ctx.state.enhance_belief.expected_charges_left()
        has_future_plus2 = (charges_left > 0.15) and (not ctx.is_terminal_shop or ctx.state.coins.value_or(0) >= 180)
        roles = compute_role_progress(ctx.state)

        scored: list[ActionScoreBreakdown] = []
        for c in cards:
            du = float(c.effective_gain)
            span = max(0, c.after_level - c.current_level)
            raw = float(span * 60)
            anti_overflow = 0.0
            tag = ""

            if du > 0 and c.target_level >= 6:
                rp_e = roles[c.role_slot] if c.role_slot in (0, 1, 2) else None
                u_r_e = (
                    sum(
                        1
                        for pc in ctx.state.potentials.values()
                        if (not pc.is_special) and pc.role_slot == c.role_slot and 1 <= pc.current_level < 6
                    )
                    if rp_e is not None
                    else 0
                )
                padding_rush = bool(
                    rp_e is not None
                    and rp_e.unopened_total > 0
                    and (rp_e.owned_count + rp_e.unopened_total) > rp_e.tau
                    and rp_e.owned_count >= rp_e.tau - 1
                    and u_r_e >= 3
                )
                if c.after_level >= 6:
                    # Finishes 5->6 or 4->6: permanently removes card from enh_eligible & owned_eligible!
                    anti_overflow += 0.38
                    if rp_e is not None and rp_e.owned_count >= rp_e.tau and rp_e.unopened_total > 0:
                        if u_r_e >= 3 and (u_r_e - 1) < 3:
                            anti_overflow += 1.40
                        elif u_r_e == 4:
                            anti_overflow += 0.55
                        elif u_r_e >= 1 and (u_r_e - 1) < 3:
                            anti_overflow += 0.35
                    tag = "满6清池"
                elif c.after_level == 5 and has_future_plus2:
                    # "尽量不给4级牌点5级，避免额外强化的两级给到5级牌"
                    anti_overflow -= 0.24
                    tag = "防4->5占+2"
                elif padding_rush:
                    # Role physically exceeds tau with u_r >= 3 (and no 4->5 +2 overflow risk): rush highest core to Lv.6!
                    anti_overflow += 0.14 + 0.12 * float(c.current_level)
                    tag = "超限角色冲6解锁空位"
                else:
                    # 1->2/3, 2->3/4, 3->4: safe stepping stone for future +2!
                    anti_overflow += 0.14 + 0.02 * c.current_level
                    tag = "安全垫级"
                if c.role_slot == 0:
                    anti_overflow += 0.04
            elif du > 0 and 2 <= c.target_level <= 5:
                anti_overflow += 0.05
                tag = f"次选Lv{c.target_level}补级"
            else:
                # Zero effective gain (e.g. Lv.1 mechanism card or 877 filler card):
                # Only if forced (all 3 cards du == 0), prefer 5->6 to shrink enh_eligible!
                anti_overflow = 0.10 if c.after_level >= 6 else -0.50
                tag = "机制/无关牌禁点"

            ev = self.obj.w_effective_u * du + anti_overflow + 0.015 * (raw / 60.0)
            scored.append(
                ActionScoreBreakdown(
                    action=DomainAction(ActionType.PICK_ENHANCE, c.slot_index),
                    total_ev=ev,
                    delta_effective_u=du,
                    delta_build_score=raw,
                    reason=f"强化{c.raw_name}({c.current_level}->{c.after_level}) ΔU={du:.0f} [{tag}]",
                )
            )

        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _decide_event(self, ctx: DecisionContext) -> PolicyDecision:
        options: tuple[EventOptionView, ...] = ctx.menu
        st = ctx.state
        lam = self._coin_shadow_price(st, is_terminal=False)
        hp = st.hp_pct.value_or(100)
        h_val = st.miracle_h.value_or(0)
        roles = compute_role_progress(st)
        ev_main_u = estimate_role_draw_expected_u(roles[0], miracle_h=h_val, floor=st.floor)
        ev_supp_u = 0.5 * (
            estimate_role_draw_expected_u(roles[1], miracle_h=h_val, floor=st.floor)
            + estimate_role_draw_expected_u(roles[2], miracle_h=h_val, floor=st.floor)
        )
        ev_party_u = estimate_party_draw_expected_u(roles, miracle_h=h_val, floor=st.floor)

        scored: list[ActionScoreBreakdown] = []
        for opt in options:
            if not opt.affordable:
                continue
            if opt.is_quiz_correct:
                scored.append(
                    ActionScoreBreakdown(
                        action=DomainAction(ActionType.PICK_EVENT_OPTION, opt.slot_index),
                        total_ev=1000.0,
                        reason=f"问答事件标准答案({opt.option_id})必选",
                    )
                )
                continue

            # 阿维650铁律：冲顶早退模式必赌10502；免早退省票模式下，保底二/三抽(p>=0.60)或低钱包(<560币下限截断高赔率)也果断博650！
            if opt.option_id == 10502:
                p_win = opt.outcomes[0].prob if opt.outcomes else 0.30
                coins_now = st.coins.value_or(400)
                if self.early_exit.enabled or p_win >= 0.50 or coins_now <= 560:
                    scored.append(
                        ActionScoreBreakdown(
                            action=DomainAction(ActionType.PICK_EVENT_OPTION, opt.slot_index),
                            total_ev=50.0,
                            coin_delta=int(round(p_win * 650 - (1.0 - p_win) * min(coins_now, 850))),
                            reason=f"阿维650事件果断博上限 (p_win={p_win:.0%}, 当前{coins_now}币)",
                        )
                    )
                    continue

            ev_total = 0.0
            ev_u = 0.0
            ev_l = 0.0
            ev_coins = 0.0
            for atom in opt.outcomes:
                p = atom.prob
                # Effective coin loss cannot exceed current wallet
                eff_coin_delta = max(-st.coins.value_or(400), atom.coin_delta)
                ev_coins += p * eff_coin_delta
                step_val = eff_coin_delta * lam

                for rarity, scope in atom.potential_draws:
                    base_u = ev_main_u if scope == "main" else (ev_supp_u if scope == "support" else ev_party_u)
                    if rarity == "rare":
                        base_u *= 1.08
                    ev_u += p * base_u
                    step_val += self.obj.w_effective_u * base_u + 0.06

                for nid, cnt in atom.specific_notes:
                    # "攻击音符接近溢出，拿随机看能不能补到短板音符" -> _note_evaluation gives 0 deficit_covered if already >= max_req!
                    dl, raw, def_cov = self._note_evaluation(st, nid, cnt)
                    ev_l += p * dl
                    overflow_pen = -0.08 if (cnt > 0 and def_cov == 0) else (0.12 if def_cov >= 3 else 0.0)
                    step_val += self.obj.w_concerto_l * dl + 0.025 * (raw / 60.0) + overflow_pen

                if atom.random_notes != 0:
                    # 中后期(>=10F且金币>=1000)不拿5随机音符换150币，避免随机扣核心音符，优先保音符
                    if atom.random_notes < 0 and atom.coin_delta > 0 and st.floor >= 10 and st.coins.value_or(0) >= 1000:
                        step_val -= 2.0
                    dl_r = atom.random_notes * 0.085
                    ev_l += p * dl_r
                    step_val += self.obj.w_concerto_l * dl_r + 0.025 * (atom.random_notes * 15.0 / 60.0)

                if atom.hp_pct_delta < 0 and hp + atom.hp_pct_delta <= 20:
                    step_val -= 2.0
                ev_total += p * step_val

            if opt.has_low_wallet_gap:
                ev_total -= 4.0

            scored.append(
                ActionScoreBreakdown(
                    action=DomainAction(ActionType.PICK_EVENT_OPTION, opt.slot_index),
                    total_ev=ev_total,
                    delta_effective_u=ev_u,
                    delta_concerto_l=ev_l,
                    coin_delta=int(round(ev_coins)),
                    reason=f"事件选项{opt.option_id or opt.slot_index} EV={ev_total:.2f}",
                )
            )

        if not scored:
            act = DomainAction(ActionType.CLOSE_EVENT)
            scored.append(ActionScoreBreakdown(act, 0.0, reason="无可选事件项，离开"))
        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _decide_settlement(self, ctx: DecisionContext) -> PolicyDecision:
        rank = ctx.menu.get("build_rank")
        eff_u = ctx.menu.get("effective_u")
        if rank is None or int(rank) <= 0:
            act = DomainAction(ActionType.HALT_MANUAL)
            return PolicyDecision(act, (ActionScoreBreakdown(act, 0.0, reason="结算识别异常，保守留存停机"),), self.policy_id)
        meets_rank = int(rank) >= self.obj.target_build_rank
        meets_u = (self.obj.target_effective_u <= 0) or (eff_u is not None and int(eff_u) >= self.obj.target_effective_u)
        if meets_rank and meets_u:
            act = DomainAction(ActionType.SETTLE_SAVE)
            return PolicyDecision(act, (ActionScoreBreakdown(act, 100.0, reason="达标保存"),), self.policy_id)
        act = DomainAction(ActionType.SETTLE_ABANDON)
        return PolicyDecision(act, (ActionScoreBreakdown(act, 1.0, reason="未达标放弃"),), self.policy_id)
