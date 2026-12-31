"""Read-only Counterfactual Rollout Regret & Headroom Diagnostic for StellaSora-Vita.

Evaluates the active production policy (``ValueNetPolicy``) on the calibrated
``WorldSimulator`` by replaying episodes and systematically testing legal
alternative actions at every key decision category:
  1. Potential Pick vs 40c Reroll (under-rerolling vs over-rerolling)
  2. Mid-shop skipped 200c full-price drinks (10F/15F overflow line check)
  3. Mid-shop skipped 45c / 72c discounted notes (note vs drink balance)
  4. Mid-shop 100c restock vs saving both refreshes for 20F
  5. Mid-shop 260c enhancer vs strictly capping at 180c
  6. Alternative card picks on POTENTIAL_PICK & ENHANCER_PICK
  7. Alternative event choices on EVENT_OPTION

Because we compute the *mean* counterfactual delta ``E[U(alt) - U(policy)]``
across independent seeds for each fixed category (not max-per-seed), the
estimates are unbiased indicators of true online optimization headroom.

Usage:
    python scripts/diagnose_rollout_regret.py --episodes 30
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import (
    ActionType,
    DecisionContext,
    DecisionKind,
    DecisionPolicy,
    DomainAction,
    PolicyDecision,
    ShopGoodView,
)
from stellasora_vita.policy.value_net import ValueNetPolicy
from stellasora_vita.sim.world_model import EpisodeSummary, WorldSimulator


def combat_dps_utility(ep: EpisodeSummary) -> float:
    """Actual combat %DPS-aligned utility (cores + 21-open + post-edit 9000 Rainbow + concerto)."""
    # Approximate post-edit Rainbow reachability: 15-note edit adds ~+3..5 concerto levels (+360..600 pts)
    est_post_edit_score = ep.final_build_score + 420
    u_core = float(ep.native_effective_grabs) * 1.35
    u_open = 6.5 if ep.all_cores_opened else -2.2 * float(ep.unopened_lv6_count) - 1.8 * float(ep.unopened_lv1_count)
    u_rainbow = 5.0 if est_post_edit_score >= 9000 else max(-5.0, (est_post_edit_score - 9000.0) / 250.0)
    u_conc = float(ep.final_concerto_l) * 0.30
    return u_core + u_open + u_rainbow + u_conc


@dataclass
class RecordedDecision:
    step_idx: int
    kind: DecisionKind
    floor: int
    shop_ordinal: int
    coins: int
    chosen: DomainAction
    alternatives: list[tuple[str, DomainAction]]


class RecordingPolicy:
    policy_id = "recorder"

    def __init__(self, base: DecisionPolicy) -> None:
        self.base = base
        self.step = 0
        self.records: list[RecordedDecision] = []

    def decide(self, ctx: DecisionContext) -> PolicyDecision:
        dec = self.base.decide(ctx)
        step_i = self.step
        self.step += 1

        chosen = dec.chosen
        coins = ctx.state.coins.value_or(0)
        alts: list[tuple[str, DomainAction]] = []

        if ctx.kind == DecisionKind.POTENTIAL_PICK:
            reroll_act = DomainAction(ActionType.REROLL_POTENTIAL)
            if chosen.type == ActionType.PICK_POTENTIAL and reroll_act in ctx.legal_actions:
                alts.append(("pot:reroll_instead_of_pick", reroll_act))
            elif chosen.type == ActionType.REROLL_POTENTIAL:
                # Best non-reroll card pick from base's ranked list
                for r in dec.ranked:
                    if r.action.type == ActionType.PICK_POTENTIAL:
                        alts.append(("pot:pick_instead_of_reroll", r.action))
                        break
            elif chosen.type == ActionType.PICK_POTENTIAL:
                for r in dec.ranked[1:2]:
                    if r.action.type == ActionType.PICK_POTENTIAL:
                        alts.append(("pot:2nd_best_card_pick", r.action))

        elif ctx.kind == DecisionKind.SHOP_SHELF and not ctx.is_terminal_shop:
            goods: tuple[ShopGoodView, ...] = ctx.menu
            if chosen.type == ActionType.EXIT_SUBMENU:
                for g in goods:
                    if g.sold_out or coins < g.price:
                        continue
                    act = DomainAction(ActionType.BUY_GOOD, g.slot_index)
                    if g.kind.startswith("drink") and g.price >= 200:
                        alts.append((f"shop_S{ctx.state.shop_ordinal}:buy_skipped_200c_drink", act))
                        break
                for g in goods:
                    if g.sold_out or coins < g.price:
                        continue
                    act = DomainAction(ActionType.BUY_GOOD, g.slot_index)
                    if g.note_id is not None and g.price <= 45:
                        alts.append((f"shop_S{ctx.state.shop_ordinal}:buy_skipped_45c_note", act))
                        break
                for g in goods:
                    if g.sold_out or coins < g.price:
                        continue
                    act = DomainAction(ActionType.BUY_GOOD, g.slot_index)
                    if g.note_id is not None and 46 <= g.price <= 75:
                        alts.append((f"shop_S{ctx.state.shop_ordinal}:buy_skipped_72c_note", act))
                        break
                restock_act = DomainAction(ActionType.RESTOCK_SHOP)
                if restock_act in ctx.legal_actions and ctx.state.shop_ordinal in (2, 3):
                    alts.append((f"shop_S{ctx.state.shop_ordinal}:restock_mid_shop", restock_act))

        elif ctx.kind == DecisionKind.SHOP_ENTRY and not ctx.is_terminal_shop:
            enh_cost = int(ctx.menu.get("enhancer_cost", 9999))
            enh_act = DomainAction(ActionType.SHOP_OPEN_ENHANCER)
            if chosen.type == ActionType.SHOP_LEAVE and enh_act in ctx.legal_actions and enh_cost == 260:
                alts.append((f"shop_S{ctx.state.shop_ordinal}:take_260c_enhance", enh_act))

        elif ctx.kind == DecisionKind.ENHANCER_PICK:
            for r in dec.ranked[1:2]:
                if r.action.type == ActionType.PICK_ENHANCE:
                    alts.append(("enhancer:2nd_best_card", r.action))

        elif ctx.kind == DecisionKind.NPC_EVENT:
            for r in dec.ranked[1:2]:
                if r.action.type == ActionType.PICK_EVENT_OPTION:
                    alts.append(("event:2nd_best_option", r.action))

        if alts:
            self.records.append(
                RecordedDecision(
                    step_idx=step_i,
                    kind=ctx.kind,
                    floor=ctx.state.floor,
                    shop_ordinal=ctx.state.shop_ordinal,
                    coins=coins,
                    chosen=chosen,
                    alternatives=alts,
                )
            )
        return dec


class ForcedStepPolicy:
    policy_id = "forced_cf"

    def __init__(self, base: DecisionPolicy, target_step: int, forced_action: DomainAction) -> None:
        self.base = base
        self.target_step = target_step
        self.forced_action = forced_action
        self.step = 0

    def decide(self, ctx: DecisionContext) -> PolicyDecision:
        s = self.step
        self.step += 1
        if s == self.target_step and self.forced_action in ctx.legal_actions:
            return PolicyDecision(chosen=self.forced_action, ranked=(), policy_id=self.policy_id)
        return self.base.decide(ctx)


def main() -> int:
    parser = argparse.ArgumentParser(description="Unbiased counterfactual rollout regret diagnostic.")
    parser.add_argument("--episodes", type=int, default=25, help="Number of episodes to audit (default: 25)")
    parser.add_argument("--base-seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cat = GameCatalog()
    sim = WorldSimulator(cat)
    base_pol = ValueNetPolicy()

    deltas_u: dict[str, list[float]] = defaultdict(list)
    deltas_grabs: dict[str, list[float]] = defaultdict(list)
    deltas_score: dict[str, list[float]] = defaultdict(list)
    deltas_open: dict[str, list[float]] = defaultdict(list)
    base_eps: list[EpisodeSummary] = []

    cf_runs = 0
    for i in range(args.episodes):
        seed = args.base_seed + i
        rec_pol = RecordingPolicy(base_pol)
        base_ep = sim.run_episode(rec_pol, seed=seed)
        base_eps.append(base_ep)
        base_u = combat_dps_utility(base_ep)

        for rec in rec_pol.records:
            for tag, alt_act in rec.alternatives:
                cf_pol = ForcedStepPolicy(base_pol, rec.step_idx, alt_act)
                cf_ep = sim.run_episode(cf_pol, seed=seed)
                cf_runs += 1
                deltas_u[tag].append(combat_dps_utility(cf_ep) - base_u)
                deltas_grabs[tag].append(float(cf_ep.native_effective_grabs - base_ep.native_effective_grabs))
                deltas_score[tag].append(float(cf_ep.final_build_score - base_ep.final_build_score))
                deltas_open[tag].append(float(int(cf_ep.all_cores_opened) - int(base_ep.all_cores_opened)))

    elapsed = time.perf_counter() - t0
    print("=" * 108)
    print(
        f"Counterfactual Rollout Regret Diagnostic | Episodes={args.episodes} | "
        f"Counterfactual Replays={cf_runs} | Time={elapsed:.1f}s"
    )
    print(
        f"Baseline (ValueNet v1 on calibrated sim): "
        f"native={statistics.mean(e.native_effective_grabs for e in base_eps):.2f} | "
        f"raw={statistics.mean(e.total_raw_grabs for e in base_eps):.2f} | "
        f"all_open={statistics.mean(int(e.all_cores_opened) for e in base_eps):.1%} | "
        f"score={statistics.mean(e.final_build_score for e in base_eps):.1f} | "
        f"concerto={statistics.mean(e.final_concerto_l for e in base_eps):.2f}"
    )
    print("=" * 108)
    print(
        f"{'Decision Category (Alternative vs Current Policy)':<44} | {'N':>4} | "
        f"{'Mean ΔU':>8} | {'ΔGrabs':>7} | {'ΔOpen%':>7} | {'ΔScore':>7} | {'Verdict'}"
    )
    print("-" * 108)

    rows = sorted(deltas_u.keys(), key=lambda k: statistics.mean(deltas_u[k]), reverse=True)
    for tag in rows:
        n = len(deltas_u[tag])
        mu = statistics.mean(deltas_u[tag])
        mg = statistics.mean(deltas_grabs[tag])
        mo = statistics.mean(deltas_open[tag]) * 100.0
        ms = statistics.mean(deltas_score[tag])
        if mu > 0.25:
            verdict = "HEADROOM (alt beats policy!)"
        elif mu < -0.25:
            verdict = "POLICY OPTIMAL"
        else:
            verdict = "NEAR-OPTIMAL / TIE"
        print(f"{tag:<44} | {n:>4} | {mu:>+8.3f} | {mg:>+7.2f} | {mo:>+6.1f}% | {ms:>+7.1f} | {verdict}")
    print("=" * 108)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
