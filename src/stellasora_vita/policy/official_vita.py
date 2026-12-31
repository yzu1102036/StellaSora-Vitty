"""Baseline #0: Faithful port of official StarTowerAutoDecision.lua.

Attribution:
- Rule hierarchy ported from client ``StarTowerAutoDecision.lua`` as documented in
  ``tower_sim_kit/SPEC.md`` §10 (default AutoPlan: upgrade tier <=180, restock reserve 800,
  reroll reserve 100, concerto notes > non-discount drinks > discount items).
"""

from __future__ import annotations

from stellasora_vita.contracts import (
    ActionScoreBreakdown,
    ActionType,
    DecisionContext,
    DecisionKind,
    DomainAction,
    EventOptionView,
    PolicyDecision,
    PotentialCardView,
    ShopGoodView,
)


class OfficialVitaBaselinePolicy:
    """Official in-game Vita priority sorter (Baseline #0 for CRN benchmarks)."""

    policy_id: str = "official_vita"

    def __init__(
        self,
        *,
        reroll_reserve: int = 100,
        restock_reserve: int = 800,
        enhancer_max_price: int = 180,
    ) -> None:
        self.reroll_reserve = reroll_reserve
        self.restock_reserve = restock_reserve
        self.enhancer_max_price = enhancer_max_price

    def decide(self, ctx: DecisionContext) -> PolicyDecision:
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
        return PolicyDecision(
            chosen=ctx.legal_actions[0],
            ranked=(ActionScoreBreakdown(ctx.legal_actions[0], 0.0, reason="fallback"),),
            policy_id=self.policy_id,
        )

    def _decide_potential(self, ctx: DecisionContext) -> PolicyDecision:
        cards: tuple[PotentialCardView, ...] = ctx.menu
        coins = ctx.state.coins.value_or(0)
        scored: list[ActionScoreBreakdown] = []

        for card in cards:
            score = 0.0
            if card.is_special and card.is_recommended:
                score = 200000.0
            elif card.is_recommended and card.current_level < card.target_level:
                score = 100000.0 + (3 - max(0, card.role_slot)) * 1000.0 + card.after_level * 100.0
            else:
                score = (3 - max(0, card.role_slot)) * 10.0 + (5.0 if card.is_rare else 0.0)
            scored.append(
                ActionScoreBreakdown(
                    action=DomainAction(ActionType.PICK_POTENTIAL, card.slot_index),
                    total_ev=score,
                    delta_effective_u=float(card.effective_gain),
                    reason=f"vita_score={score:.0f}",
                )
            )

        best = max(scored, key=lambda x: x.total_ev)
        reroll_action = DomainAction(ActionType.REROLL_POTENTIAL)
        if (
            best.total_ev < 100000.0
            and reroll_action in ctx.legal_actions
            and coins >= ctx.reroll_cost + self.reroll_reserve
        ):
            rr = ActionScoreBreakdown(
                action=reroll_action,
                total_ev=100001.0,
                coin_delta=-ctx.reroll_cost,
                reason="vita_no_preset_reroll",
            )
            scored.append(rr)

        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _decide_shop_entry(self, ctx: DecisionContext) -> PolicyDecision:
        enh_cost = int(ctx.menu.get("enhancer_cost", 9999))
        can_enh = bool(ctx.menu.get("can_enhance", False))
        visited = ctx.state.shop_shelf_visited_this_floor

        if not visited and DomainAction(ActionType.SHOP_OPEN_SHELF) in ctx.legal_actions:
            act = DomainAction(ActionType.SHOP_OPEN_SHELF)
            return PolicyDecision(act, (ActionScoreBreakdown(act, 100.0, reason="vita_buy_first"),), self.policy_id)

        if can_enh and (enh_cost <= self.enhancer_max_price or ctx.is_terminal_shop):
            act = DomainAction(ActionType.SHOP_OPEN_ENHANCER)
            if act in ctx.legal_actions:
                return PolicyDecision(
                    act,
                    (ActionScoreBreakdown(act, 90.0, coin_delta=-enh_cost, reason="vita_enhancer"),),
                    self.policy_id,
                )

        act = DomainAction(ActionType.SHOP_LEAVE)
        return PolicyDecision(act, (ActionScoreBreakdown(act, 0.0, reason="vita_leave"),), self.policy_id)

    def _decide_shop_shelf(self, ctx: DecisionContext) -> PolicyDecision:
        goods: tuple[ShopGoodView, ...] = ctx.menu
        coins = ctx.state.coins.value_or(0)
        needed_notes: set[int] = set()
        for g in ctx.state.concerto_goals:
            if g.current_level < len(g.thresholds_by_level):
                needed_notes.update(g.thresholds_by_level[g.current_level].keys())

        scored: list[ActionScoreBreakdown] = []
        for good in goods:
            if good.sold_out or coins < good.price:
                continue
            # SPEC §5.3 official priority: concerto note > full main > full random > disc note > disc main > disc random
            is_disc = good.discount_tier < 10
            if good.note_id is not None and good.note_id in needed_notes:
                score = 600.0 if not is_disc else 350.0
            elif good.kind == "drink_main":
                score = 500.0 if not is_disc else 250.0
            elif good.kind == "drink_random":
                score = 400.0 if not is_disc else 200.0
            elif ctx.is_terminal_shop:
                score = 10.0  # Spend all on terminal floor
            else:
                continue
            scored.append(
                ActionScoreBreakdown(
                    action=DomainAction(ActionType.BUY_GOOD, good.slot_index),
                    total_ev=score,
                    coin_delta=-good.price,
                    reason=f"vita_shop_{good.kind}_p{good.price}",
                )
            )

        if not scored:
            restock_act = DomainAction(ActionType.RESTOCK_SHOP)
            if (
                restock_act in ctx.legal_actions
                and coins >= ctx.restock_cost
                and (ctx.is_terminal_shop or coins > self.restock_reserve)
            ):
                scored.append(
                    ActionScoreBreakdown(
                        action=restock_act,
                        total_ev=50.0,
                        coin_delta=-ctx.restock_cost,
                        reason="vita_restock",
                    )
                )

        exit_act = DomainAction(ActionType.EXIT_SUBMENU)
        scored.append(ActionScoreBreakdown(action=exit_act, total_ev=0.0, reason="vita_exit_shelf"))
        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _decide_enhancer(self, ctx: DecisionContext) -> PolicyDecision:
        cards: tuple[PotentialCardView, ...] = ctx.menu
        scored = [
            ActionScoreBreakdown(
                action=DomainAction(ActionType.PICK_ENHANCE, c.slot_index),
                total_ev=float(c.effective_gain) * 100.0 + (10.0 if c.is_recommended else 0.0),
                delta_effective_u=float(c.effective_gain),
                reason="vita_enhance_pick",
            )
            for c in cards
        ]
        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)

    def _decide_event(self, ctx: DecisionContext) -> PolicyDecision:
        options: tuple[EventOptionView, ...] = ctx.menu
        scored: list[ActionScoreBreakdown] = []
        for opt in options:
            if not opt.affordable:
                continue
            if opt.is_quiz_correct:
                score = 1_000_000.0
            else:
                has_pot = any(a.potential_draws for a in opt.outcomes)
                has_note = any(a.specific_notes or a.random_notes > 0 for a in opt.outcomes)
                ev_coins = sum(a.prob * a.coin_delta for a in opt.outcomes)
                score = (500.0 if has_pot else 0.0) + (100.0 if has_note else 0.0) + ev_coins * 0.5
            scored.append(
                ActionScoreBreakdown(
                    action=DomainAction(ActionType.PICK_EVENT_OPTION, opt.slot_index),
                    total_ev=score,
                    reason=f"vita_event_{opt.option_id}",
                )
            )
        if not scored:
            act = DomainAction(ActionType.CLOSE_EVENT)
            scored.append(ActionScoreBreakdown(act, 0.0, reason="vita_close_event"))
        scored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=scored[0].action, ranked=tuple(scored), policy_id=self.policy_id)
