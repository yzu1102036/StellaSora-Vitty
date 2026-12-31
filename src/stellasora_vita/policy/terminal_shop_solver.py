"""Exact combinatorial solver for the 20F terminal shop (coins salvage value = 0).

Because there are at most 8 shelf slots (2^8 = 256 subsets), we evaluate every
feasible subset of shelf goods + optimal subsequent enhancer pulls in <1ms to
maximize the exact terminal objective J(s) = w_U*ΔU + w_L*ΔL + w_score*ΔBuildScore/60.
"""

from __future__ import annotations

from dataclasses import dataclass

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import (
    ActionScoreBreakdown,
    ActionType,
    CanonicalRunState,
    DomainAction,
    ObjectiveConfig,
    ShopGoodView,
)


@dataclass(frozen=True, slots=True)
class TerminalShopPlan:
    buy_slots: tuple[int, ...]
    enhancer_pulls: int
    total_cost: int
    total_value: float
    delta_u: float
    delta_l: float
    delta_build_score: float


def _expected_drink_value(
    good: ShopGoodView,
    state: CanonicalRunState,
    obj: ObjectiveConfig,
) -> tuple[float, float, float]:
    """Return (delta_u, delta_l, delta_build_score) expected from buying one potential drink."""
    h_left = max(0, 10 - state.miracle_h.value_or(0))
    # Main targeted drink hits preset cards reliably; random drink hits slightly lower
    if good.kind == "drink_main":
        exp_u = 1.65 if h_left > 0 else 1.25
        exp_raw_lvls = 2.1 if h_left > 0 else 1.5
    else:
        exp_u = 1.25 if h_left > 0 else 0.95
        exp_raw_lvls = 1.8 if h_left > 0 else 1.35
    return exp_u, 0.0, exp_raw_lvls * 60.0


def _expected_enhancer_pull_value(state: CanonicalRunState) -> tuple[float, float]:
    """Return (expected_delta_u, expected_raw_score) for one enhancer pull."""
    exp_delta = 1.0 + state.enhance_belief.expected_plus2_prob()
    if not state.potentials:
        # Mid-run / dry-run start before owned potentials are committed: conservative hit prior
        return 0.85 * exp_delta, exp_delta * 60.0
    eligible = [c for c in state.potentials.values() if not c.is_special and 1 <= c.current_level < 6]
    if not eligible:
        return 0.0, 0.0
    want = [c for c in eligible if c.current_level < c.target_level]
    m = len(eligible)
    k = len(want)
    # Probability at least 1 of min(3, m) uniformly sampled cards is a wanted preset card
    if k == 0:
        p_hit = 0.0
    elif m <= 3:
        p_hit = 1.0
    else:
        # 1 - C(m-k, 3) / C(m, 3)
        non = m - k
        if non < 3:
            p_hit = 1.0
        else:
            p_hit = 1.0 - (non * (non - 1) * (non - 2)) / (m * (m - 1) * (m - 2))
    exp_u = p_hit * exp_delta
    return exp_u, exp_delta * 60.0


def solve_terminal_shop(
    state: CanonicalRunState,
    shelf: tuple[ShopGoodView, ...],
    obj: ObjectiveConfig,
    *,
    enhancer_tiers: tuple[int, ...] = (60, 120, 180, 260, 340, 540, 740),
) -> TerminalShopPlan:
    """Find the exact globally optimal (shelf subset + enhancer pulls) plan on 20F."""
    coins = state.coins.value_or(0)
    avail = [g for g in shelf if not g.sold_out]
    n = len(avail)

    base_notes = {nid: obs.value_or(0) for nid, obs in state.notes.items()}
    base_conc_l = state.active_concerto_levels()
    enh_u, enh_raw = _expected_enhancer_pull_value(state)
    can_enhance_any = enh_raw > 0.0

    # Precompute cumulative cost and value of k consecutive enhancer pulls from current paid_index
    enh_costs: list[int] = [0]
    enh_vals: list[tuple[float, float]] = [(0.0, 0.0)]  # (cum_u, cum_raw)
    if can_enhance_any:
        free_avail = state.enhancer_free_available
        paid_idx = state.enhancer_paid_index
        cum_c = 0
        cum_u = 0.0
        cum_r = 0.0
        # Up to 7 pulls on 20F
        for pull_i in range(7):
            if free_avail:
                step_c = 0
                free_avail = False
            else:
                step_c = enhancer_tiers[min(paid_idx, len(enhancer_tiers) - 1)]
                paid_idx += 1
            if cum_c + step_c > coins:
                break
            cum_c += step_c
            # Slight diminishing return on multiple pulls
            decay = 0.96 ** pull_i
            cum_u += enh_u * decay
            cum_r += enh_raw * decay
            enh_costs.append(cum_c)
            enh_vals.append((cum_u, cum_r))

    best = TerminalShopPlan((), 0, 0, -1e9, 0.0, 0.0, 0.0)

    # Exact enumeration over 2^n subsets (n <= 8 -> at most 256 subsets)
    for mask in range(1 << n):
        cost = 0
        drink_u = 0.0
        drink_raw = 0.0
        note_adds: dict[int, int] = {}
        note_raw = 0.0
        chosen_slots: list[int] = []

        feasible = True
        for i in range(n):
            if not (mask & (1 << i)):
                continue
            g = avail[i]
            cost += g.price
            if cost > coins:
                feasible = False
                break
            chosen_slots.append(g.slot_index)
            if g.kind in ("drink_main", "drink_random"):
                du, _, dr = _expected_drink_value(g, state, obj)
                drink_u += du
                drink_raw += dr
            elif g.note_id is not None:
                note_adds[g.note_id] = note_adds.get(g.note_id, 0) + g.note_count
                note_raw += g.note_count * 15.0
        if not feasible:
            continue

        # Exact concerto level delta under this note combination
        if note_adds and state.concerto_goals:
            sim_notes = dict(base_notes)
            for nid, add in note_adds.items():
                sim_notes[nid] = sim_notes.get(nid, 0) + add
            new_conc_l = sum(
                GameCatalog.recompute_concerto_level(goal, sim_notes)
                for goal in state.concerto_goals
            )
            delta_l = float(max(0, new_conc_l - base_conc_l))
        else:
            delta_l = 0.0

        # Spend remaining coins on as many enhancer pulls as fit
        rem = coins - cost
        best_e_idx = 0
        for e_idx, ec in enumerate(enh_costs):
            if ec <= rem:
                best_e_idx = e_idx
            else:
                break

        eu, er = enh_vals[best_e_idx]
        tot_u = drink_u + eu
        tot_raw = drink_raw + note_raw + delta_l * 120.0 + er
        tot_val = obj.w_effective_u * tot_u + obj.w_concerto_l * delta_l + obj.w_build_score * (tot_raw / 60.0)
        tot_cost = cost + enh_costs[best_e_idx]

        # Tie-break: higher value, then lower cost (saves coins for restock if needed)
        if tot_val > best.total_value + 1e-9 or (
            abs(tot_val - best.total_value) <= 1e-9 and tot_cost < best.total_cost
        ):
            best = TerminalShopPlan(
                buy_slots=tuple(chosen_slots),
                enhancer_pulls=best_e_idx,
                total_cost=tot_cost,
                total_value=tot_val,
                delta_u=tot_u,
                delta_l=delta_l,
                delta_build_score=tot_raw,
            )

    return best


def rank_terminal_shelf_actions(
    state: CanonicalRunState,
    shelf: tuple[ShopGoodView, ...],
    obj: ObjectiveConfig,
    *,
    restock_cost: int = 100,
    can_restock: bool = False,
) -> list[ActionScoreBreakdown]:
    """Convert the optimal 20F terminal shop plan into ranked shelf actions."""
    plan = solve_terminal_shop(state, shelf, obj)
    coins = state.coins.value_or(0)
    shelf_by_slot = {g.slot_index: g for g in shelf}
    ranked: list[ActionScoreBreakdown] = []

    if plan.buy_slots:
        # Execute highest-priority item in the exact optimal subset first (drinks & discounted notes first)
        ordered = sorted(
            plan.buy_slots,
            key=lambda s: (0 if shelf_by_slot[s].kind.startswith("drink") else 1, shelf_by_slot[s].price),
        )
        first_slot = ordered[0]
        g = shelf_by_slot[first_slot]
        ranked.append(
            ActionScoreBreakdown(
                action=DomainAction(ActionType.BUY_GOOD, first_slot),
                total_ev=plan.total_value,
                delta_effective_u=plan.delta_u,
                delta_concerto_l=plan.delta_l,
                delta_build_score=plan.delta_build_score,
                coin_delta=-g.price,
                reason=f"20F最优组合买入({g.kind} {g.price}币, 全案ΔU={plan.delta_u:.2f} ΔL={plan.delta_l:.0f})",
            )
        )
    elif can_restock and coins >= restock_cost + 200:
        # On 20F, restocking (100c) for 100-200c drinks beats paying 340-740c on the enhancer!
        ranked.append(
            ActionScoreBreakdown(
                action=DomainAction(ActionType.RESTOCK_SHOP),
                total_ev=2.5,
                coin_delta=-restock_cost,
                reason="20F货架买完且余币充裕，100币刷新继续买特饮/音符",
            )
        )

    exit_reason = (
        f"20F返回菜单去强化机({plan.enhancer_pulls}次)"
        if plan.enhancer_pulls > 0
        else "20F货架购买完毕，返回离开星塔"
    )
    ranked.append(
        ActionScoreBreakdown(
            action=DomainAction(ActionType.EXIT_SUBMENU),
            total_ev=0.5 if not plan.buy_slots and plan.enhancer_pulls > 0 else 0.0,
            reason=exit_reason,
        )
    )
    ranked.sort(key=lambda x: x.total_ev, reverse=True)
    return ranked
