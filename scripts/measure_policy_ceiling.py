"""Read-only Theoretical Policy Ceiling & Headroom Estimator for StellaSora-Vita.

Measures three tiers on the exact same calibrated POMDP seeds (e.g. 2026..2075):
  1. Production Policy (v1.3-valuenet-v3)
  2. Oracle-VisibleOnly (2-pass hindsight over ONLY visible/non-peeking choices:
     which of the 3 visible cards to pick, visible shop goods to buy/skip,
     enhancer target, NPC event option — keeping reroll & restock decisions fixed
     so it cannot "cheat" by peeking at hidden reroll/restock RNG).
  3. Oracle-FullHindsight (2-pass hindsight over ALL decisions including 40c
     rerolls and 100c shop restocks — absolute unreachable mathematical ceiling).

Also attributes every gain in ``Oracle-VisibleOnly`` and ``Oracle-FullHindsight``
by decision category so we can see *where* any remaining headroom lives.

Usage:
    python scripts/measure_policy_ceiling.py --episodes 50
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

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
    est_post_edit_score = ep.final_build_score + 420
    u_core = float(ep.native_effective_grabs) * 1.35
    u_open = 6.5 if ep.all_cores_opened else -2.2 * float(ep.unopened_lv6_count) - 1.8 * float(ep.unopened_lv1_count)
    u_rainbow = 5.0 if est_post_edit_score >= 9000 else max(-5.0, (est_post_edit_score - 9000.0) / 250.0)
    u_conc = float(ep.final_concerto_l) * 0.30
    return u_core + u_open + u_rainbow + u_conc


def _categorize_alt(ctx: DecisionContext, chosen: DomainAction, alt: DomainAction) -> str:
    if ctx.kind == DecisionKind.POTENTIAL_PICK:
        if alt.type == ActionType.REROLL_POTENTIAL:
            return "pot:reroll_instead_of_pick"
        if chosen.type == ActionType.REROLL_POTENTIAL:
            return "pot:pick_instead_of_reroll"
        return "pot:alt_visible_card"
    if ctx.kind == DecisionKind.SHOP_SHELF:
        tag = "20F" if ctx.is_terminal_shop else f"S{ctx.state.shop_ordinal}"
        if alt.type == ActionType.RESTOCK_SHOP:
            return f"shop_{tag}:restock"
        if chosen.type == ActionType.RESTOCK_SHOP:
            return f"shop_{tag}:skip_restock"
        if alt.type == ActionType.EXIT_SUBMENU:
            return f"shop_{tag}:skip_buy"
        if alt.type == ActionType.BUY_GOOD:
            goods: tuple[ShopGoodView, ...] = ctx.menu
            g = next((x for x in goods if x.slot_index == alt.slot_index), None)
            if g is not None and g.kind.startswith("drink"):
                return f"shop_{tag}:buy_drink"
            if g is not None and g.note_id is not None:
                return f"shop_{tag}:buy_note"
            return f"shop_{tag}:buy_other"
        return f"shop_{tag}:other"
    if ctx.kind == DecisionKind.SHOP_ENTRY:
        tag = "20F" if ctx.is_terminal_shop else f"S{ctx.state.shop_ordinal}"
        return f"shop_{tag}:entry_enh_vs_leave"
    if ctx.kind == DecisionKind.ENHANCER_PICK:
        return "enhancer:alt_card"
    if ctx.kind == DecisionKind.NPC_EVENT:
        return "event:alt_option"
    return f"{ctx.kind.name}:alt"


def _candidate_alternatives(
    ctx: DecisionContext,
    dec: PolicyDecision,
    allow_rng_peek: bool,
) -> list[tuple[str, DomainAction]]:
    """Return compact high-leverage legal alternatives to test at this step."""
    chosen = dec.chosen
    alts: list[tuple[str, DomainAction]] = []
    if ctx.kind == DecisionKind.POTENTIAL_PICK:
        # 2nd best visible card + reroll/pick toggle
        picked_alt_card = False
        for r in dec.ranked:
            act = r.action
            if act == chosen:
                continue
            if act.type == ActionType.REROLL_POTENTIAL or chosen.type == ActionType.REROLL_POTENTIAL:
                if allow_rng_peek:
                    alts.append((_categorize_alt(ctx, chosen, act), act))
                    if chosen.type == ActionType.REROLL_POTENTIAL:
                        break
            elif not picked_alt_card and act.type == ActionType.PICK_POTENTIAL:
                alts.append((_categorize_alt(ctx, chosen, act), act))
                picked_alt_card = True
        if allow_rng_peek and chosen.type != ActionType.REROLL_POTENTIAL:
            rr = DomainAction(ActionType.REROLL_POTENTIAL)
            if rr in ctx.legal_actions and all(a != rr for _, a in alts):
                alts.append((_categorize_alt(ctx, chosen, rr), rr))

    elif ctx.kind == DecisionKind.ENHANCER_PICK:
        for r in dec.ranked[:2]:
            if r.action != chosen:
                alts.append((_categorize_alt(ctx, chosen, r.action), r.action))
                break

    elif ctx.kind == DecisionKind.NPC_EVENT:
        for r in dec.ranked[:2]:
            if r.action != chosen:
                alts.append((_categorize_alt(ctx, chosen, r.action), r.action))
                break

    elif ctx.kind == DecisionKind.SHOP_ENTRY:
        for act in ctx.legal_actions:
            if act != chosen and act.type in (ActionType.SHOP_OPEN_ENHANCER, ActionType.SHOP_LEAVE):
                alts.append((_categorize_alt(ctx, chosen, act), act))

    elif ctx.kind == DecisionKind.SHOP_SHELF:
        coins = ctx.state.coins.value_or(0)
        goods: tuple[ShopGoodView, ...] = ctx.menu
        seen_cats: set[str] = set()
        for act in ctx.legal_actions:
            if act == chosen:
                continue
            if not allow_rng_peek and (
                act.type == ActionType.RESTOCK_SHOP or chosen.type == ActionType.RESTOCK_SHOP
            ):
                continue
            cat = _categorize_alt(ctx, chosen, act)
            if act.type == ActionType.BUY_GOOD:
                g = next((x for x in goods if x.slot_index == act.slot_index), None)
                if g is None or g.sold_out or coins < g.price:
                    continue
            if cat in seen_cats:
                continue
            seen_cats.add(cat)
            alts.append((cat, act))

    return alts


class OverridePolicy:
    """Replays ``base`` with fixed step overrides ``overrides[step_idx] = action``."""

    policy_id = "override"

    def __init__(
        self,
        base: DecisionPolicy,
        overrides: dict[int, DomainAction],
        *,
        record_steps: bool = False,
        allow_rng_peek: bool = False,
    ) -> None:
        self.base = base
        self.overrides = overrides
        self.record_steps = record_steps
        self.allow_rng_peek = allow_rng_peek
        self.step = 0
        self.step_candidates: list[tuple[int, DomainAction, list[tuple[str, DomainAction]]]] = []

    def decide(self, ctx: DecisionContext) -> PolicyDecision:
        idx = self.step
        self.step += 1
        if idx in self.overrides and self.overrides[idx] in ctx.legal_actions:
            chosen = self.overrides[idx]
            return PolicyDecision(policy_id=self.policy_id, chosen=chosen, ranked=())
        dec = self.base.decide(ctx)
        if self.record_steps:
            alts = _candidate_alternatives(ctx, dec, self.allow_rng_peek)
            if alts:
                self.step_candidates.append((idx, dec.chosen, alts))
        return dec


def optimize_seed_hindsight(
    sim: WorldSimulator,
    base: DecisionPolicy,
    seed: int,
    *,
    allow_rng_peek: bool,
    max_edits: int = 4,
) -> tuple[EpisodeSummary, dict[str, list[float]]]:
    """Single-pass forward greedy hindsight search (fast & clean upper bound)."""
    overrides: dict[int, DomainAction] = {}
    rec = OverridePolicy(base, overrides, record_steps=True, allow_rng_peek=allow_rng_peek)
    best_ep = sim.run_episode(rec, seed=seed)
    best_u = combat_dps_utility(best_ep)
    cat_gains: dict[str, list[float]] = defaultdict(list)

    # Evaluate every candidate step once in forward order; commit any improvement immediately
    # (re-recording suffix only when a commit happens, capped at max_edits commits per seed).
    cursor = 0
    commits = 0
    while commits < max_edits:
        found = False
        for step_idx, _orig_act, alts in rec.step_candidates:
            if step_idx < cursor:
                continue
            best_local_u = best_u
            best_local_ep = best_ep
            best_local_act: DomainAction | None = None
            best_local_cat: str | None = None
            for cat, alt_act in alts:
                trial_ov = dict(overrides)
                trial_ov[step_idx] = alt_act
                ep_try = sim.run_episode(OverridePolicy(base, trial_ov), seed=seed)
                u_try = combat_dps_utility(ep_try)
                if u_try > best_local_u + 0.15:
                    best_local_u = u_try
                    best_local_ep = ep_try
                    best_local_act = alt_act
                    best_local_cat = cat
            if best_local_act is not None and best_local_cat is not None:
                cat_gains[best_local_cat].append(best_local_u - best_u)
                overrides[step_idx] = best_local_act
                best_u = best_local_u
                best_ep = best_local_ep
                cursor = step_idx + 1
                commits += 1
                # Re-record suffix from the new trajectory
                rec = OverridePolicy(base, overrides, record_steps=True, allow_rng_peek=allow_rng_peek)
                best_ep = sim.run_episode(rec, seed=seed)
                best_u = combat_dps_utility(best_ep)
                found = True
                break
        if not found:
            break

    return best_ep, cat_gains


def summarize(label: str, eps: list[EpisodeSummary]) -> str:
    n = len(eps)
    nat = sum(e.native_effective_grabs for e in eps) / n
    raw = sum(e.total_raw_grabs for e in eps) / n
    ao = sum(1 for e in eps if e.all_cores_opened) / n * 100.0
    r9 = sum(1 for e in eps if e.final_build_score >= 9000) / n * 100.0
    sc = sum(e.final_build_score for e in eps) / n
    pe_r9 = sum(1 for e in eps if e.final_build_score + 420 >= 9000) / n * 100.0
    g78 = sum(1 for e in eps if e.native_effective_grabs >= 78 and e.final_build_score >= 9000) / n * 100.0
    g80r = sum(1 for e in eps if e.total_raw_grabs >= 80 and e.final_build_score >= 9000) / n * 100.0
    util = sum(combat_dps_utility(e) for e in eps) / n
    return (
        f"{label:24s} | nat={nat:5.2f} raw={raw:5.2f} all_open={ao:5.1f}% "
        f"r9000={r9:5.1f}%({sc:6.1f}) pe9000={pe_r9:5.1f}% g78n={g78:4.1f}% g80r={g80r:5.1f}% util={util:6.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed-start", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cat = GameCatalog()
    sim = WorldSimulator(cat)
    base_pol = ValueNetPolicy()

    base_eps: list[EpisodeSummary] = []
    vis_eps: list[EpisodeSummary] = []
    full_eps: list[EpisodeSummary] = []
    vis_cats: dict[str, list[float]] = defaultdict(list)
    full_cats: dict[str, list[float]] = defaultdict(list)

    for i in range(args.episodes):
        seed = args.seed_start + i
        base_eps.append(sim.run_episode(base_pol, seed=seed))

        ep_v, cg_v = optimize_seed_hindsight(sim, base_pol, seed, allow_rng_peek=False, max_edits=4)
        vis_eps.append(ep_v)
        for k, vals in cg_v.items():
            vis_cats[k].extend(vals)

        ep_f, cg_f = optimize_seed_hindsight(sim, base_pol, seed, allow_rng_peek=True, max_edits=4)
        full_eps.append(ep_f)
        for k, vals in cg_f.items():
            full_cats[k].extend(vals)

        if (i + 1) % 5 == 0 or (i + 1) == args.episodes:
            print(f"  progress: {i + 1}/{args.episodes} seeds ({time.perf_counter() - t0:.1f}s)", flush=True)

    dt = time.perf_counter() - t0
    print(f"\n=== Policy Ceiling Analysis ({args.episodes} calibrated seeds {args.seed_start}..{args.seed_start+args.episodes-1}, {dt:.1f}s) ===")
    print(summarize("v1.3-valuenet-v3 (prod)", base_eps))
    print(summarize("Oracle-VisibleOnly", vis_eps))
    print(summarize("Oracle-FullHindsight", full_eps))

    print("\n--- Oracle-VisibleOnly Gain Attribution (Top Categories, NO reroll/restock RNG peeking) ---")
    print(f"{'Category':30s} | {'Count':>5s} | {'Total ΔU':>9s} | {'Avg ΔU/ep':>9s}")
    print("-" * 64)
    for k, vals in sorted(vis_cats.items(), key=lambda kv: -sum(kv[1]))[:12]:
        print(f"{k:30s} | {len(vals):5d} | {sum(vals):+9.2f} | {sum(vals)/args.episodes:+9.3f}")

    print("\n--- Oracle-FullHindsight Gain Attribution (Top Categories, INCLUDES RNG peeking) ---")
    print(f"{'Category':30s} | {'Count':>5s} | {'Total ΔU':>9s} | {'Avg ΔU/ep':>9s}")
    print("-" * 64)
    for k, vals in sorted(full_cats.items(), key=lambda kv: -sum(kv[1]))[:12]:
        print(f"{k:30s} | {len(vals):5d} | {sum(vals):+9.2f} | {sum(vals)/args.episodes:+9.3f}")


if __name__ == "__main__":
    main()
