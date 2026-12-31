"""TDD Contract Tests for Phase 2 Universal White-Box Polish (Option A).

Locks in 4 scale-invariant, dual-codebase improvements verified by 8-team 500-ep CRN:
  1. 3-slot padding rush (concentrating levels onto highest-level core when a role's mandatory
     targets exceed tau and u_r >= 3) in BOTH offline ``AweiFormulaPolicy`` and live ``CeilingLedger``.
  2. Heavy-mechanism Lv.1 slot-lock prevention when ``unopened_total > max(0, tau - owned_count)``.
  3. Partial-level targets (``2 <= target_level <= 5``, e.g. real Water team 薇洛 target=3) scored
     positively once role's Lv.6 cores are opened (never penalized as junk, never slot-locking Lv.6).
  4. Dynamic ``max_native``-scaled ``_projected_terminal_score`` so low-grab teams (Earth 69 / Light 72)
     accurately anticipate Rainbow 9000 needs.
"""

from __future__ import annotations

from fractions import Fraction

from stellasora_vita.contracts import (
    ActionType,
    CanonicalRunState,
    DecisionContext,
    DecisionKind,
    DomainAction,
    EnhanceBelief,
    Observed,
    PotentialCardView,
)
from stellasora_vita.maa_bridge import _ensure_substrate_importable
from stellasora_vita.policy.awei_formula import AweiFormulaPolicy

LIGHT_CHENSHA50_CODE = "AAAAogAAAHMAAABrzbADbYbBgAAMAGwAAAAA"


def _setup_live() -> None:
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)


def test_offline_3slot_padding_rush_concentrates_highest_core_on_overcap_role() -> None:
    pol = AweiFormulaPolicy(enable_877_block=True)
    # 尘沙 (8+0 > tau=6) has 6 cores opened at [4, 4, 3, 2, 2, 2] (u_0=6 >= 3, 2 cores still unopened!)
    # Must prioritize 4->5 over 2->3 in BOTH potential pick and enhancer to rush Lv.6 and unlock u_0 < 3!
    levels = (4, 4, 3, 2, 2, 2)
    pots = {
        f"r0_c{i}": PotentialCardView(0, None, f"r0_c{i}", 0, False, True, True, lv, 6, lv)
        for i, lv in enumerate(levels)
    }
    state = CanonicalRunState(
        tower_id=109,
        route_node=24,
        floor=12,
        shop_ordinal=2,
        coins=Observed.read(900),
        potentials=pots,
        special_count=4,
        miracle_h=Observed.carried(10),
        enhance_belief=EnhanceBelief(((1, 1, Fraction(1)),)),  # +2 charges still remaining
        role_preset_targets=((8, 0), (2, 0), (1, 0)),
    )
    offers = (
        PotentialCardView(0, None, "r0_c3", 0, False, True, True, 2, 6, 3),  # 2->3
        PotentialCardView(1, None, "r0_c0", 0, False, True, True, 4, 6, 5),  # 4->5 (rushes Lv.6!)
        PotentialCardView(2, None, "r0_c2", 0, False, True, True, 3, 6, 4),  # 3->4
    )
    ctx_pot = DecisionContext(
        kind=DecisionKind.POTENTIAL_PICK,
        is_terminal_shop=False,
        state=state,
        menu=offers,
        legal_actions=tuple(DomainAction(ActionType.PICK_POTENTIAL, i) for i in range(3)),
    )
    assert pol.decide(ctx_pot).chosen == DomainAction(ActionType.PICK_POTENTIAL, 1)

    # Enhancer when +2 charges are exhausted (no 4->5 overflow risk) also concentrates 4->5 > 3->4 > 2->3!
    state_no_p2 = CanonicalRunState(
        tower_id=109,
        route_node=24,
        floor=12,
        shop_ordinal=2,
        coins=Observed.read(900),
        potentials=pots,
        special_count=4,
        miracle_h=Observed.carried(10),
        enhance_belief=EnhanceBelief(((5, 0, Fraction(1)),)),  # all 5 +2 charges already used
        role_preset_targets=((8, 0), (2, 0), (1, 0)),
    )
    ctx_enh = DecisionContext(
        kind=DecisionKind.ENHANCER_PICK,
        is_terminal_shop=False,
        state=state_no_p2,
        menu=offers,
        legal_actions=tuple(DomainAction(ActionType.PICK_ENHANCE, i) for i in range(3)),
    )
    assert pol.decide(ctx_enh).chosen == DomainAction(ActionType.PICK_ENHANCE, 1)


def test_live_3slot_padding_rush_concentrates_highest_core_on_overcap_role() -> None:
    _setup_live()
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    decoded = decode_share_code(LIGHT_CHENSHA50_CODE, lang="cn", treat_all_lv1_as_must=True)
    owned = {
        ("尘沙（源初）", "裁光折跃"): 4,
        ("尘沙（源初）", "觉悟·极闪"): 4,
        ("尘沙（源初）", "流光浪影"): 3,
        ("尘沙（源初）", "灼目的烈阳"): 2,
        ("尘沙（源初）", "群星的闪耀"): 2,
        ("尘沙（源初）", "百战的不屈"): 2,
    }
    ledger = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=frozenset(),
        harmonies_spec=[],
        harmony_weights=[],
        master_note="melody_of_lux",
        core_note_ids=("melody_of_lux",),
        core_note_freq={"melody_of_lux": 6},
        owned_levels=owned,
        pink_core_count=4,
        note_counts={"melody_of_lux": 30},
        coins=900,
        shop_visits=2,
        in_shop=False,
        shop_type="normal",
        shop_refresh_remaining=2,
        plus3_used=10,
        plus3_reliable=True,
        enhance_plus2_used=5,  # no +2 overflow conflict
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
    )
    r0 = ledger.roles[0]
    v_4to5 = ledger.card_transition_value(r0, "裁光折跃", "lv6", 4, 5, is_enhance=False)
    v_2to3 = ledger.card_transition_value(r0, "灼目的烈阳", "lv6", 2, 3, is_enhance=False)
    assert v_4to5 > v_2to3 + 0.2, f"Expected live 3-slot padding rush 4->5 ({v_4to5}) > 2->3 ({v_2to3})"


def test_offline_partial_target_level_3_opens_after_lv6_cores_without_slot_lock() -> None:
    pol = AweiFormulaPolicy(enable_877_block=True)
    # Real Water team 薇洛: all 4 Lv.6 cores already opened -> target=3 card must be picked positively!
    pots = {
        f"r2_c{i}": PotentialCardView(0, None, f"r2_c{i}", 2, False, True, True, 4, 6, 4)
        for i in range(4)
    }
    state = CanonicalRunState(
        tower_id=209,
        route_node=20,
        floor=12,
        shop_ordinal=2,
        coins=Observed.read(800),
        potentials=pots,
        special_count=4,
        miracle_h=Observed.carried(10),
        role_preset_targets=((5, 0), (3, 0), (4, 0)),
    )
    offers = (
        PotentialCardView(0, None, "海色轻柔", 2, False, False, True, 0, 3, 2),  # target=3, du=2
        PotentialCardView(1, None, "r2_junk_a", 2, False, False, False, 0, 0, 2),
        PotentialCardView(2, None, "r2_junk_b", 2, False, False, False, 0, 0, 1),
    )
    ctx = DecisionContext(
        kind=DecisionKind.POTENTIAL_PICK,
        is_terminal_shop=False,
        state=state,
        menu=offers,
        legal_actions=(
            DomainAction(ActionType.PICK_POTENTIAL, 0),
            DomainAction(ActionType.PICK_POTENTIAL, 1),
            DomainAction(ActionType.PICK_POTENTIAL, 2),
            DomainAction(ActionType.REROLL_POTENTIAL),
        ),
        reroll_cost=40,
    )
    dec = pol.decide(ctx)
    assert dec.chosen == DomainAction(ActionType.PICK_POTENTIAL, 0)
    assert "污染池" not in dec.ranked[0].reason


def test_offline_heavy_mech_lv1_slot_lock_prevention() -> None:
    pol = AweiFormulaPolicy(enable_877_block=True)
    pots = {
        f"r1_c{i}": PotentialCardView(0, None, f"r1_c{i}", 1, False, True, True, 3, 6, 3)
        for i in range(3)
    }
    state = CanonicalRunState(
        tower_id=309,
        route_node=20,
        floor=13,
        shop_ordinal=2,
        coins=Observed.read(800),
        potentials=pots,
        special_count=4,
        miracle_h=Observed.carried(10),
        role_preset_targets=((4, 2), (3, 3), (3, 2)),
    )
    offers = (
        PotentialCardView(0, None, "r1_c0", 1, False, True, True, 3, 6, 4),        # +1 upgrade (du=1)
        PotentialCardView(1, None, "r1_mech_0", 1, False, True, True, 0, 1, 1),    # unopened Lv.1 under slot-lock (du=1)
        PotentialCardView(2, None, "r1_junk", 1, False, False, False, 0, 0, 1),
    )
    ctx = DecisionContext(
        kind=DecisionKind.POTENTIAL_PICK,
        is_terminal_shop=False,
        state=state,
        menu=offers,
        legal_actions=(
            DomainAction(ActionType.PICK_POTENTIAL, 0),
            DomainAction(ActionType.PICK_POTENTIAL, 1),
            DomainAction(ActionType.PICK_POTENTIAL, 2),
            DomainAction(ActionType.REROLL_POTENTIAL),
        ),
        reroll_cost=40,
    )
    dec = pol.decide(ctx)
    assert dec.chosen == DomainAction(ActionType.PICK_POTENTIAL, 1)


def test_offline_projected_terminal_score_scales_with_team_max_native() -> None:
    pol = AweiFormulaPolicy(enable_877_block=True)
    st_earth = CanonicalRunState(
        floor=5,
        shop_ordinal=1,
        role_preset_targets=((5, 1), (3, 1), (2, 1)),
    )
    st_wind = CanonicalRunState(
        floor=5,
        shop_ordinal=1,
        role_preset_targets=((5, 1), (3, 2), (4, 0)),
    )
    assert pol._projected_terminal_score(st_earth) < pol._projected_terminal_score(st_wind) - 150.0


def test_live_must1_slot_lock_boost_on_f12_plus() -> None:
    """Verify live CeilingLedger applies slot_lock_boost to unopened must1 cards on shop_visits >= 2."""
    _setup_live()
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code
    from tests.test_awei_and_valuenet import USER_WIND_CODE

    decoded = decode_share_code(USER_WIND_CODE, lang="cn", treat_all_lv1_as_must=True)
    # 埃莉诺 (role 1, 3+2=5) owns 3 Lv.6 cores + 1 filler (c_1=4, free_slots=1 < unopened_must1=2 -> slot-locked!)
    owned = {
        ("埃莉诺", "动力增压"): 4,
        ("埃莉诺", "战力增幅"): 4,
        ("埃莉诺", "歼灭余响"): 4,
        ("埃莉诺", "引力坍缩"): 1,  # filler pushes c_1=4 -> free_slots=1 < 2 unopened must1!
    }
    def _make_ledger(visits: int) -> CeilingLedger:
        return CeilingLedger(
            decoded_preset=decoded,
            forbidden_names=frozenset(),
            harmonies_spec=[],
            harmony_weights=[],
            master_note="melody_of_ventus",
            core_note_ids=("melody_of_ventus",),
            core_note_freq={"melody_of_ventus": 6},
            owned_levels=owned,
            pink_core_count=4,
            note_counts={"melody_of_ventus": 25},
            coins=800,
            shop_visits=visits,
            in_shop=False,
            shop_type="normal",
            shop_refresh_remaining=2,
            plus3_used=10,
            plus3_reliable=True,
            enhance_plus2_used=2,
            enhance_streak_f=0,
            obs_p=False,
            obs_q=False,
            non_edit_mode=True,
            enable_877_block=True,
        )

    l_early = _make_ledger(1)
    l_late = _make_ledger(2)
    v_early = l_early.card_transition_value(l_early.roles[1], "力场牵引", "must1", 0, 1, is_enhance=False)
    v_late = l_late.card_transition_value(l_late.roles[1], "力场牵引", "must1", 0, 1, is_enhance=False)
    assert v_late > v_early + 1.5, f"Expected F12+ slot_lock_boost on must1: late={v_late} vs early={v_early}"

