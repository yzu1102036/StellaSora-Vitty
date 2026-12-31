"""Tests for shop anti-400c-trap, 20F terminal combinatorial solver, and settlement safety gate."""

from stellasora_vita.contracts import (
    ActionType,
    CanonicalRunState,
    ConcertoGoal,
    DecisionContext,
    DecisionKind,
    DomainAction,
    Observed,
    ShopGoodView,
)
from stellasora_vita.policy.analytical_ev import AnalyticalEVPolicy
from stellasora_vita.policy.terminal_shop_solver import solve_terminal_shop


def test_midgame_shop_rejects_400_coin_note_bundle_trap() -> None:
    """Regression for REBOOT_HANDOFF §3 Mistake 1: MUST buy 100c/160c drinks, NEVER 400c full-price x15."""
    shelf = (
        ShopGoodView(0, "drink_random", price=100, discount_tier=5, sold_out=False),
        ShopGoodView(1, "drink_main", price=160, discount_tier=8, sold_out=False, target_role_slot=0),
        ShopGoodView(2, "note_5", price=72, discount_tier=8, sold_out=False, note_id=90014, note_count=5),
        ShopGoodView(3, "note_15", price=400, discount_tier=10, sold_out=False, note_id=90012, note_count=15),
    )
    ctx = DecisionContext(
        kind=DecisionKind.SHOP_SHELF,
        is_terminal_shop=False,
        state=CanonicalRunState(floor=5, shop_ordinal=1, coins=Observed.read(600)),
        menu=shelf,
        legal_actions=(
            DomainAction(ActionType.BUY_GOOD, 0),
            DomainAction(ActionType.BUY_GOOD, 1),
            DomainAction(ActionType.BUY_GOOD, 2),
            DomainAction(ActionType.BUY_GOOD, 3),
            DomainAction(ActionType.EXIT_SUBMENU),
        ),
    )
    dec = AnalyticalEVPolicy().decide(ctx)
    assert dec.chosen in (
        DomainAction(ActionType.BUY_GOOD, 0),
        DomainAction(ActionType.BUY_GOOD, 1),
    )
    # Verify 400c full-price x15 is not even ranked above exit
    bad_ranks = [r for r in dec.ranked if r.action == DomainAction(ActionType.BUY_GOOD, 3)]
    assert not bad_ranks or bad_ranks[0].total_ev < 0.0


def test_20f_terminal_solver_completes_concerto_threshold() -> None:
    """On 20F with 150 coins and 5 notes short of L2 concerto, exact solver buys the 45c note + 100c drink."""
    goal = ConcertoGoal(
        group_id=30011,
        current_level=1,
        thresholds_by_level=({90011: 10}, {90011: 25}),
    )
    state = CanonicalRunState(
        floor=20,
        shop_ordinal=4,
        coins=Observed.read(150),
        notes={90011: Observed.read(20)},
        concerto_goals=(goal,),
        enhancer_free_available=False,
        enhancer_paid_index=2,  # 180c > 150c
    )
    shelf = (
        ShopGoodView(0, "drink_random", price=100, discount_tier=5, sold_out=False),
        ShopGoodView(1, "note_5", price=45, discount_tier=5, sold_out=False, note_id=90011, note_count=5),
        ShopGoodView(2, "note_5", price=90, discount_tier=10, sold_out=False, note_id=90014, note_count=5),
    )
    plan = solve_terminal_shop(state, shelf, AnalyticalEVPolicy().obj)
    assert set(plan.buy_slots) == {0, 1}
    assert plan.delta_l == 1.0
    assert plan.total_cost == 145


def test_settlement_unknown_rank_triggers_protective_halt() -> None:
    ctx = DecisionContext(
        kind=DecisionKind.SETTLEMENT,
        is_terminal_shop=True,
        state=CanonicalRunState(floor=20),
        menu={"build_rank": None, "effective_u": 40},
        legal_actions=(
            DomainAction(ActionType.SETTLE_SAVE),
            DomainAction(ActionType.SETTLE_ABANDON),
            DomainAction(ActionType.HALT_MANUAL),
        ),
    )
    dec = AnalyticalEVPolicy().decide(ctx)
    assert dec.chosen == DomainAction(ActionType.HALT_MANUAL)
