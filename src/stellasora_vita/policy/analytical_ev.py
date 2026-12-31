"""Phase 1 Flagship: Transparent Analytical EV Policy (POMDP + Per-Shop Reset + 20F Solver).

Uses only public state + Bayesian posteriors (EnhanceBelief / CoinBelief) from
``DecisionContext``. Completely white-box, unit-testable, and immune to the
400-coin full-price note-bundle trap.
"""

from __future__ import annotations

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
from stellasora_vita.policy.terminal_shop_solver import (
    _expected_drink_value,
    _expected_enhancer_pull_value,
    rank_terminal_shelf_actions,
    solve_terminal_shop,
)


class AnalyticalEVPolicy:
    """White-box marginal expected-value policy with 20F exact combinatorial solver."""

    policy_id: str = "analytical_ev_v1"

    def __init__(
        self,
        objective: ObjectiveConfig | None = None,
        early_exit: EarlyExitConfig | None = None,
    ) -> None:
        self.obj = objective or ObjectiveConfig()
        self.early_exit = early_exit or EarlyExitConfig()

    def _coin_shadow_price(self, state: CanonicalRunState, *, is_terminal: bool) -> float:
        """Opportunity cost of 1 coin in objective J units.

        - On 20F terminal shop: coins have 0 salvage value after leaving -> shadow price = 0.
        - Early floors (F1-F11): coins are scarce & valuable for 60c enhancers and 100c 50%-off drinks.
        - Mid-late floors (F12-F19): shadow price relaxes smoothly as remaining shops decrease.
        """
        if is_terminal:
            return 0.0
        coins = state.coins.value_or(400)
        # Base value: ~0.0085 J per coin early (100c 50%-off drink worth ~1.3 J -> clearly +EV;
        # 400c x15 note bundle worth ~0.3 J -> deeply -EV!).
        if state.floor <= 5:
            base = 0.0095
        elif state.floor <= 12:
            base = 0.0082
        elif state.floor <= 19:
            base = 0.0068
        else:
            base = 0.0040
        # Abundance discount when wallet is very flush
        if coins > 1800:
            base *= 0.80
        elif coins < 300:
            base *= 1.25
        return base

    def _note_marginal_value(
        self,
        state: CanonicalRunState,
        note_id: int,
        count: int,
    ) -> tuple[float, float]:
        """Return (expected_delta_concerto_l, raw_build_score_gain) for gaining ``count`` notes."""
        raw_score = count * 15.0
        if not state.concerto_goals or count <= 0:
            return 0.0, raw_score

        base_notes = {nid: obs.value_or(0) for nid, obs in state.notes.items()}
        sim_notes = dict(base_notes)
        sim_notes[note_id] = sim_notes.get(note_id, 0) + count

        exact_l_gain = 0.0
        bottleneck_progress = 0.0
        for goal in state.concerto_goals:
            before_l = GameCatalog.recompute_concerto_level(goal, base_notes)
            after_l = GameCatalog.recompute_concerto_level(goal, sim_notes)
            exact_l_gain += max(0, after_l - before_l)
            # Partial progress toward next level if this note is strictly needed
            if after_l < len(goal.thresholds_by_level):
                req = goal.thresholds_by_level[after_l]
                if note_id in req:
                    cur = base_notes.get(note_id, 0)
                    need = req[note_id]
                    if cur < need:
                        useful = min(count, need - cur)
                        # Weight higher if close to completing the next concerto tier
                        total_deficit = sum(max(0, r - base_notes.get(nid, 0)) for nid, r in req.items())
                        frac = useful / max(15.0, float(total_deficit))
                        bottleneck_progress += frac * 0.55

        return exact_l_gain + bottleneck_progress, raw_score + exact_l_gain * 120.0

    def _check_early_exit(self, ctx: DecisionContext) -> PolicyDecision | None:
        if not self.early_exit.enabled:
            return None
        if self.early_exit.exit_on_105_fail and ctx.state.gamble_105_failed:
            act = DomainAction(ActionType.GIVE_UP_RUN)
            return PolicyDecision(
                chosen=act,
                ranked=(ActionScoreBreakdown(act, 9999.0, reason="早退开关触发：650赌局失败重开"),),
                policy_id=self.policy_id,
            )
        if (
            self.early_exit.min_f12_coins > 0
            and ctx.state.floor == 12
            and ctx.state.coins.is_known
            and (ctx.state.coins.value or 0) < self.early_exit.min_f12_coins
        ):
            act = DomainAction(ActionType.GIVE_UP_RUN)
            return PolicyDecision(
                chosen=act,
                ranked=(ActionScoreBreakdown(act, 9999.0, reason="早退开关触发：F12金币低于检查点"),),
                policy_id=self.policy_id,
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

    def _decide_potential(self, ctx: DecisionContext) -> PolicyDecision:
        cards: tuple[PotentialCardView, ...] = ctx.menu
        lam = self._coin_shadow_price(ctx.state, is_terminal=ctx.is_terminal_shop)
        coins = ctx.state.coins.value_or(0)
        h_left = max(0, 10 - ctx.state.miracle_h.value_or(0))
        scored: list[ActionScoreBreakdown] = []

        for card in cards:
            if card.is_special:
                ev = 100.0 if card.is_recommended else 10.0
                scored.append(
                    ActionScoreBreakdown(
                        action=DomainAction(ActionType.PICK_POTENTIAL, card.slot_index),
                        total_ev=ev,
                        delta_effective_u=1.0 if card.is_recommended else 0.0,
                        delta_build_score=180.0,
                        reason="推荐核心粉牌必选" if card.is_recommended else "非推荐粉牌备选",
                    )
                )
                continue

            du = float(card.effective_gain)
            raw_delta = float(max(0, card.after_level - card.current_level) * 60)
            # Slight tie-breaker: prefer main role, new 0->3 high-burst preset cards, rare cards
            tie = (0.04 if card.role_slot == 0 else 0.0) + (0.02 if card.is_rare else 0.0)
            ev = self.obj.w_effective_u * du + self.obj.w_build_score * (raw_delta / 60.0) + tie
            scored.append(
                ActionScoreBreakdown(
                    action=DomainAction(ActionType.PICK_POTENTIAL, card.slot_index),
                    total_ev=ev,
                    delta_effective_u=du,
                    delta_build_score=raw_delta,
                    reason=f"{card.raw_name} ΔU={du:.0f} ({card.current_level}->{card.after_level})",
                )
            )

        best_card = max(scored, key=lambda x: x.total_ev)
        reroll_act = DomainAction(ActionType.REROLL_POTENTIAL)
        if reroll_act in ctx.legal_actions and coins >= ctx.reroll_cost:
            # Expected ΔU from a fresh 3-card draw (higher while h_left > 0 gives 0->3 cards!)
            exp_rr_u = 1.45 if h_left > 0 else 1.05
            reroll_ev = self.obj.w_effective_u * exp_rr_u - ctx.reroll_cost * lam
            # Only reroll if current best card gives 0 effective preset gain (or tiny gain with flush wallet)
            if best_card.delta_effective_u <= 0.0 and reroll_ev > best_card.total_ev:
                scored.append(
                    ActionScoreBreakdown(
                        action=reroll_act,
                        total_ev=reroll_ev,
                        future_ev=self.obj.w_effective_u * exp_rr_u,
                        coin_delta=-ctx.reroll_cost,
                        reason=f"三张均无有效预设增益，40币刷新期望ΔU={exp_rr_u:.2f}",
                    )
                )

        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _decide_shop_entry(self, ctx: DecisionContext) -> PolicyDecision:
        enh_cost = int(ctx.menu.get("enhancer_cost", 9999))
        can_enh = bool(ctx.menu.get("can_enhance", False))
        visited = ctx.state.shop_shelf_visited_this_floor
        lam = self._coin_shadow_price(ctx.state, is_terminal=ctx.is_terminal_shop)

        if ctx.is_terminal_shop:
            # On 20F terminal shop: visit shelf first if not visited, else execute enhancer pulls from solver
            shelf = ctx.menu.get("shelf")
            if not visited and DomainAction(ActionType.SHOP_OPEN_SHELF) in ctx.legal_actions:
                act = DomainAction(ActionType.SHOP_OPEN_SHELF)
                return PolicyDecision(act, (ActionScoreBreakdown(act, 10.0, reason="20F先进货架评估最优组合"),), self.policy_id)
            if can_enh and DomainAction(ActionType.SHOP_OPEN_ENHANCER) in ctx.legal_actions:
                enh_u, enh_raw = _expected_enhancer_pull_value(ctx.state)
                if enh_u > 0 or (self.obj.w_build_score > 0 and enh_raw > 0):
                    act = DomainAction(ActionType.SHOP_OPEN_ENHANCER)
                    return PolicyDecision(
                        act,
                        (ActionScoreBreakdown(act, 5.0, coin_delta=-enh_cost, reason=f"20F终局强化({enh_cost}币)"),),
                        self.policy_id,
                    )
            act = DomainAction(ActionType.SHOP_LEAVE)
            return PolicyDecision(act, (ActionScoreBreakdown(act, 0.0, reason="20F资源榨干，离开星塔"),), self.policy_id)

        # Mid-game shop (F5 / F12 / F19): exploit per-shop reset (0c / 60c / high-pity 120c)
        scored: list[ActionScoreBreakdown] = []
        if can_enh and DomainAction(ActionType.SHOP_OPEN_ENHANCER) in ctx.legal_actions:
            enh_u, enh_raw = _expected_enhancer_pull_value(ctx.state)
            enh_val = self.obj.w_effective_u * enh_u + self.obj.w_build_score * (enh_raw / 60.0)
            net_enh = enh_val - enh_cost * lam
            if enh_cost == 0 or net_enh > 0.15:
                scored.append(
                    ActionScoreBreakdown(
                        action=DomainAction(ActionType.SHOP_OPEN_ENHANCER),
                        total_ev=net_enh + (2.0 if enh_cost == 0 else 0.0),
                        delta_effective_u=enh_u,
                        coin_delta=-enh_cost,
                        reason=f"强化机({enh_cost}币, P+2={ctx.state.enhance_belief.expected_plus2_prob():.0%}, E[ΔU]={enh_u:.2f})",
                    )
                )

        if not visited and DomainAction(ActionType.SHOP_OPEN_SHELF) in ctx.legal_actions:
            scored.append(
                ActionScoreBreakdown(
                    action=DomainAction(ActionType.SHOP_OPEN_SHELF),
                    total_ev=1.0,
                    reason="先逛商店货架检查5折/8折特饮与协奏音符",
                )
            )

        leave_act = DomainAction(ActionType.SHOP_LEAVE)
        scored.append(ActionScoreBreakdown(action=leave_act, total_ev=0.0, reason="本店高性价比项已完，上楼"))
        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _decide_shop_shelf(self, ctx: DecisionContext) -> PolicyDecision:
        goods: tuple[ShopGoodView, ...] = ctx.menu
        restock_act = DomainAction(ActionType.RESTOCK_SHOP)
        can_restock = restock_act in ctx.legal_actions

        if ctx.is_terminal_shop:
            ranked = rank_terminal_shelf_actions(
                ctx.state,
                goods,
                self.obj,
                restock_cost=ctx.restock_cost,
                can_restock=can_restock,
            )
            return PolicyDecision(chosen=ranked[0].action, ranked=tuple(ranked), policy_id=self.policy_id)

        coins = ctx.state.coins.value_or(0)
        lam = self._coin_shadow_price(ctx.state, is_terminal=False)
        scored: list[ActionScoreBreakdown] = []

        for g in goods:
            if g.sold_out or coins < g.price:
                continue
            if g.kind in ("drink_main", "drink_random"):
                du, dl, raw = _expected_drink_value(g, ctx.state, self.obj)
                gross = self.obj.w_effective_u * du + self.obj.w_build_score * (raw / 60.0)
                net = gross - g.price * lam
                if net > 0.05:
                    scored.append(
                        ActionScoreBreakdown(
                            action=DomainAction(ActionType.BUY_GOOD, g.slot_index),
                            total_ev=net,
                            delta_effective_u=du,
                            delta_build_score=raw,
                            coin_delta=-g.price,
                            reason=f"买{g.kind}({g.price}币 {g.discount_tier}折, E[ΔU]={du:.2f})",
                        )
                    )
            elif g.note_id is not None:
                dl, raw = self._note_marginal_value(ctx.state, g.note_id, g.note_count)
                gross = self.obj.w_concerto_l * dl + self.obj.w_build_score * (raw / 60.0)
                net = gross - g.price * lam
                if net > 0.05:
                    scored.append(
                        ActionScoreBreakdown(
                            action=DomainAction(ActionType.BUY_GOOD, g.slot_index),
                            total_ev=net,
                            delta_concerto_l=dl,
                            delta_build_score=raw,
                            coin_delta=-g.price,
                            reason=f"买音符{g.note_id}×{g.note_count}({g.price}币, ΔL={dl:.2f})",
                        )
                    )

        # Consider 100-coin restock only when no high-EV items remain and wallet is flush
        if not scored and can_restock and coins >= ctx.restock_cost + 500:
            # E6 restock kernel gives ~1.76 half-price items -> expected surplus ~0.85 J
            restock_net = 0.85 - ctx.restock_cost * lam
            if restock_net > 0.05:
                scored.append(
                    ActionScoreBreakdown(
                        action=restock_act,
                        total_ev=restock_net,
                        coin_delta=-ctx.restock_cost,
                        reason=f"余币充裕({coins})，100币刷新博5折特饮",
                    )
                )

        exit_act = DomainAction(ActionType.EXIT_SUBMENU)
        scored.append(ActionScoreBreakdown(action=exit_act, total_ev=0.0, reason="货架无正收益商品，返回菜单"))
        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _decide_enhancer(self, ctx: DecisionContext) -> PolicyDecision:
        cards: tuple[PotentialCardView, ...] = ctx.menu
        scored: list[ActionScoreBreakdown] = []
        for c in cards:
            du = float(c.effective_gain)
            raw = float(max(0, c.after_level - c.current_level) * 60)
            ev = self.obj.w_effective_u * du + self.obj.w_build_score * (raw / 60.0) + (0.03 if c.role_slot == 0 else 0.0)
            scored.append(
                ActionScoreBreakdown(
                    action=DomainAction(ActionType.PICK_ENHANCE, c.slot_index),
                    total_ev=ev,
                    delta_effective_u=du,
                    delta_build_score=raw,
                    reason=f"强化{c.raw_name} ({c.current_level}->{c.after_level}, ΔU={du:.0f})",
                )
            )
        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _decide_event(self, ctx: DecisionContext) -> PolicyDecision:
        options: tuple[EventOptionView, ...] = ctx.menu
        lam = self._coin_shadow_price(ctx.state, is_terminal=False)
        hp = ctx.state.hp_pct.value_or(100)
        h_left = max(0, 10 - ctx.state.miracle_h.value_or(0))
        scored: list[ActionScoreBreakdown] = []

        for opt in options:
            if not opt.affordable:
                continue
            if opt.is_quiz_correct:
                scored.append(
                    ActionScoreBreakdown(
                        action=DomainAction(ActionType.PICK_EVENT_OPTION, opt.slot_index),
                        total_ev=1000.0,
                        reason=f"问答事件正确答案({opt.option_id})必选",
                    )
                )
                continue

            ev_total = 0.0
            ev_u = 0.0
            ev_l = 0.0
            ev_coins = 0.0
            for atom in opt.outcomes:
                p = atom.prob
                ev_coins += p * atom.coin_delta
                step_val = atom.coin_delta * lam
                for rarity, scope in atom.potential_draws:
                    base_u = 1.60 if scope == "main" else (1.35 if rarity == "rare" else 1.15)
                    if h_left > 0:
                        base_u += 0.25
                    ev_u += p * base_u
                    step_val += self.obj.w_effective_u * base_u + self.obj.w_build_score * 1.5
                for nid, cnt in atom.specific_notes:
                    dl, raw = self._note_marginal_value(ctx.state, nid, cnt)
                    ev_l += p * dl
                    step_val += self.obj.w_concerto_l * dl + self.obj.w_build_score * (raw / 60.0)
                if atom.random_notes != 0:
                    # Average random note has ~0.04 concerto progress per note
                    dl_r = atom.random_notes * 0.035
                    ev_l += p * dl_r
                    step_val += self.obj.w_concerto_l * dl_r + self.obj.w_build_score * (atom.random_notes * 15.0 / 60.0)
                if atom.hp_pct_delta < 0 and hp + atom.hp_pct_delta <= 25:
                    # Only penalize HP loss if it risks dying (speed-run auto-battle is safe above 25%)
                    step_val -= 2.5
                ev_total += p * step_val

            # Avoid low-wallet undefined random-loss gap if safer positive option exists
            if opt.has_low_wallet_gap:
                ev_total -= 5.0

            scored.append(
                ActionScoreBreakdown(
                    action=DomainAction(ActionType.PICK_EVENT_OPTION, opt.slot_index),
                    total_ev=ev_total,
                    delta_effective_u=ev_u,
                    delta_concerto_l=ev_l,
                    coin_delta=int(round(ev_coins)),
                    reason=f"事件选项{opt.option_id or opt.slot_index} EV={ev_total:.2f} (Δ币={ev_coins:+.0f}, ΔU={ev_u:.2f})",
                )
            )

        if not scored:
            act = DomainAction(ActionType.CLOSE_EVENT)
            scored.append(ActionScoreBreakdown(act, 0.0, reason="无可负担选项，关闭事件"))
        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _decide_settlement(self, ctx: DecisionContext) -> PolicyDecision:
        rank = ctx.menu.get("build_rank")
        eff_u = ctx.menu.get("effective_u")
        if rank is None or int(rank) <= 0:
            act = DomainAction(ActionType.HALT_MANUAL)
            return PolicyDecision(
                act,
                (ActionScoreBreakdown(act, 0.0, reason="结算纪录等级识别失败，保护性停机防误删"),),
                self.policy_id,
            )
        meets_rank = int(rank) >= self.obj.target_build_rank
        meets_u = (self.obj.target_effective_u <= 0) or (eff_u is not None and int(eff_u) >= self.obj.target_effective_u)
        if meets_rank and meets_u:
            act = DomainAction(ActionType.SETTLE_SAVE)
            return PolicyDecision(
                act,
                (ActionScoreBreakdown(act, 100.0, reason=f"达标(L{rank} >= L{self.obj.target_build_rank})，保存纪录并停机"),),
                self.policy_id,
            )
        act = DomainAction(ActionType.SETTLE_ABANDON)
        return PolicyDecision(
            act,
            (ActionScoreBreakdown(act, 1.0, reason=f"未达标(L{rank} < L{self.obj.target_build_rank})，放弃重开"),),
            self.policy_id,
        )
