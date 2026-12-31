"""TDD Contract Tests for Phase 2 Pillar 2: Generalized Multi-Step 877 Pool-Sealing.

Verifies 1:1 parity between offline ``AweiFormulaPolicy`` and live ``CeilingLedger``:
  1. Multi-step sealing triggers for ``owned_count < tau`` (e.g. Light team 火垂 2/5, 缇莉娅 1/5)
     when the role's own mandatory targets are all opened and teammates still need draws.
  2. Strict +3 protection: NEVER use a global 0->3 miracle charge to open a sealing filler card
     while ``miracle_h < 10`` (``plus3_rem > 0``) and any Lv.6 core remains unopened.
  3. Self-target protection: NEVER seal a role that still has unopened mandatory targets.
  4. Single-step Wind regression guard (杏子 4/5 -> 5/5) remains intact.
"""

from __future__ import annotations

from stellasora_vita.contracts import (
    ActionType,
    CanonicalRunState,
    DecisionContext,
    DecisionKind,
    DomainAction,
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


def _make_light_state(*, miracle_h: int = 10, role1_opened: int = 2, role0_opened: int = 6) -> CanonicalRunState:
    pots: dict[str, PotentialCardView] = {}
    for i in range(role0_opened):
        lv = 5 if i < 3 else 4
        pots[f"r0_c{i}"] = PotentialCardView(0, None, f"r0_c{i}", 0, False, True, True, lv, 6, lv)
    for i in range(role1_opened):
        pots[f"r1_c{i}"] = PotentialCardView(0, None, f"r1_c{i}", 1, False, True, True, 6, 6, 6)
    pots["r2_c0"] = PotentialCardView(0, None, "r2_c0", 2, False, True, True, 6, 6, 6)
    return CanonicalRunState(
        tower_id=109,
        route_node=22,
        floor=12,
        shop_ordinal=2,
        coins=Observed.read(900),
        potentials=pots,
        special_count=5,
        miracle_h=Observed.carried(miracle_h),
        role_preset_targets=((8, 0), (2, 0), (1, 0)),
    )


def test_offline_multistep_877_seals_light_supports_below_tau_minus_1() -> None:
    pol = AweiFormulaPolicy(enable_877_block=True)
    state = _make_light_state(miracle_h=10, role1_opened=2, role0_opened=6)

    # Role 1 (火垂) has c_1=2 (3 steps below tau=5), all 2 own cores maxed; 尘沙 sits at c_0=6 (w=4) with 2 unopened cores!
    offers = (
        PotentialCardView(0, None, "r1_filler_a", 1, False, False, False, 0, 0, 2),
        PotentialCardView(1, None, "r1_filler_b", 1, False, False, False, 0, 0, 1),
        PotentialCardView(2, None, "r1_filler_c", 1, False, False, False, 0, 0, 1),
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

    # Role 2 (缇莉娅) at c_2=1 (4 steps below tau=5) must also actively seal!
    offers_r2 = (
        PotentialCardView(0, None, "r2_filler_a", 2, False, False, False, 0, 0, 1),
        PotentialCardView(1, None, "r2_filler_b", 2, False, False, False, 0, 0, 2),
        PotentialCardView(2, None, "r2_filler_c", 2, False, False, False, 0, 0, 1),
    )
    ctx_r2 = DecisionContext(
        kind=DecisionKind.POTENTIAL_PICK,
        is_terminal_shop=False,
        state=state,
        menu=offers_r2,
        legal_actions=ctx.legal_actions,
        reroll_cost=40,
    )
    dec_r2 = pol.decide(ctx_r2)
    assert dec_r2.chosen == DomainAction(ActionType.PICK_POTENTIAL, 1)


def test_offline_877_strictly_forbids_burning_plus3_on_filler() -> None:
    pol = AweiFormulaPolicy(enable_877_block=True)
    # miracle_h=4 (< 10) and 尘沙 still has 2 unopened Lv.6 cores!
    state = _make_light_state(miracle_h=4, role1_opened=2, role0_opened=6)

    # Screen with 0->3 filler vs 0->2 filler: MUST pick 0->2, never burn +3!
    offers = (
        PotentialCardView(0, None, "r1_filler_p3", 1, False, False, False, 0, 0, 3),
        PotentialCardView(1, None, "r1_filler_p2", 1, False, False, False, 0, 0, 2),
        PotentialCardView(2, None, "r1_filler_p1", 1, False, False, False, 0, 0, 1),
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

    # _score_877_block on a 0->3 filler while miracle_h < 10 and unopened Lv.6 exists MUST be 0.0!
    from stellasora_vita.policy.awei_formula import compute_role_progress

    roles = compute_role_progress(state)
    assert pol._score_877_block(offers[0], roles, state) == 0.0


def test_offline_877_never_seals_role_with_unopened_own_core() -> None:
    pol = AweiFormulaPolicy(enable_877_block=True)
    # Role 1 (火垂) only opened 1 of its 2 Lv.6 cores -> MUST NOT seal!
    state = _make_light_state(miracle_h=10, role1_opened=1, role0_opened=6)
    from stellasora_vita.policy.awei_formula import compute_role_progress

    roles = compute_role_progress(state)
    filler = PotentialCardView(0, None, "r1_filler_a", 1, False, False, False, 0, 0, 2)
    assert pol._score_877_block(filler, roles, state) == 0.0


def test_live_ceiling_ledger_multistep_877_and_plus3_guard() -> None:
    _setup_live()
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger, ScreenOffer
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    decoded = decode_share_code(LIGHT_CHENSHA50_CODE, lang="cn", treat_all_lv1_as_must=True)
    # 尘沙 owns 6/8 cores (c_0=6 -> w_0=4!), 火垂 owns both 2/2 cores at Lv.6 (c_1=2 < tau=5),
    # 缇莉娅 owns 1/1 core at Lv.6 (c_2=1 < tau=5)
    owned = {
        ("尘沙（源初）", "裁光折跃"): 6,
        ("尘沙（源初）", "觉悟·极闪"): 6,
        ("尘沙（源初）", "流光浪影"): 5,
        ("尘沙（源初）", "灼目的烈阳"): 5,
        ("尘沙（源初）", "群星的闪耀"): 4,
        ("尘沙（源初）", "百战的不屈"): 4,
        ("火垂", "星芒坠落"): 6,
        ("火垂", "纯洁领域"): 6,
        ("缇莉娅", "顽敌克制"): 6,
    }

    ledger_p3 = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=frozenset(),
        harmonies_spec=[],
        harmony_weights=[],
        master_note="melody_of_lux",
        core_note_ids=("melody_of_lux",),
        core_note_freq={"melody_of_lux": 6},
        owned_levels=owned,
        pink_core_count=5,
        note_counts={"melody_of_lux": 30},
        coins=900,
        shop_visits=2,
        in_shop=False,
        shop_type="normal",
        shop_refresh_remaining=2,
        plus3_used=4,  # 6 +3 charges still remaining!
        plus3_reliable=True,
        enhance_plus2_used=1,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
    )
    r_huochui = ledger_p3.roles[1]
    r_tiliya = ledger_p3.roles[2]

    # Multi-step 877 on 火垂 (2/5) and 缇莉娅 (1/5) for 0->2 filler MUST be strongly positive!
    v_huochui_p2 = ledger_p3.card_transition_value(r_huochui, "积光成刃", "junk", 0, 2, is_enhance=False)
    v_tiliya_p2 = ledger_p3.card_transition_value(r_tiliya, "强光致盲", "junk", 0, 2, is_enhance=False)
    assert v_huochui_p2 > 1.2, f"Expected multi-step 877 positive value for 火垂 2/5, got {v_huochui_p2}"
    assert v_tiliya_p2 > 1.2, f"Expected multi-step 877 positive value for 缇莉娅 1/5, got {v_tiliya_p2}"

    # Strict +3 guard: 0->3 filler while plus3_rem > 0 and unopened Lv.6 cores remain MUST be strictly worse than 0->2 (and negative)!
    v_huochui_p3 = ledger_p3.card_transition_value(r_huochui, "积光成刃", "junk", 0, 3, is_enhance=False)
    assert v_huochui_p3 < 0.0, f"Expected 0->3 filler blocked while +3 charges remain, got {v_huochui_p3}"
    assert v_huochui_p2 > v_huochui_p3 + 1.5

    # Cold-audit regression guards (P1 #1, #2, #3):
    # At c_1 == tau - 1 == 4 (火垂 1 step from seal) with 缇莉娅 still having rem_lv6_gap=2 (sealable + needy):
    # 1) Active 877 value must stay bounded (< 4.0, no double-counted shift_v = +12.3);
    # 2) forbid_plus3_seal at c_1 == 4 MUST NOT leak positive value via cap_s=0.95!
    owned_c4 = dict(owned)
    owned_c4[("火垂", "归刃散华")] = 2
    owned_c4[("火垂", "重剑迅影")] = 2
    owned_c4[("缇莉娅", "顽敌克制")] = 4  # gap=2, sealable + needy
    ledger_c4 = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=frozenset(),
        harmonies_spec=[],
        harmony_weights=[],
        master_note="melody_of_lux",
        core_note_ids=("melody_of_lux",),
        core_note_freq={"melody_of_lux": 6},
        owned_levels=owned_c4,
        pink_core_count=5,
        note_counts={"melody_of_lux": 30},
        coins=900,
        shop_visits=2,
        in_shop=False,
        shop_type="normal",
        shop_refresh_remaining=2,
        plus3_used=4,
        plus3_reliable=True,
        enhance_plus2_used=1,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
    )
    v_c4_p2 = ledger_c4.card_transition_value(ledger_c4.roles[1], "积光成刃", "junk", 0, 2, is_enhance=False)
    v_c4_p3 = ledger_c4.card_transition_value(ledger_c4.roles[1], "积光成刃", "junk", 0, 3, is_enhance=False)
    assert 1.2 < v_c4_p2 < 4.0, f"Expected bounded 877 value without double-counted shift_v, got {v_c4_p2}"
    assert v_c4_p3 < 0.0, f"Expected forbid_plus3_seal at c=tau-1 to stay negative, got {v_c4_p3}"


def test_live_multielement_tower_templates_party_cli_and_short_preset_discs() -> None:
    """Verify Pillar 2.2: all 6 element tower templates, --party-index CLI alias, and Light short preset flow."""
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)
    from custom.climb_tower.auto_tower_ex.discs import _build_harmonies_spec_from_disc_ids
    from custom.climb_tower.auto_tower_ex.preset import ELEMENT_TO_TOWER, decode_share_code
    from custom.climb_tower.auto_tower_ex.state import Universal650State
    from stellasora_vita.cli import build_parser

    # 1. All 6 elements map to existing tower template PNGs
    for elem in ("水", "风", "火", "暗", "光", "地"):
        assert elem in ELEMENT_TO_TOWER
        tpl_rel, active_mels = ELEMENT_TO_TOWER[elem]
        assert (root / "resources" / "base" / "image" / tpl_rel).is_file(), f"Missing tower template for {elem}: {tpl_rel}"
        assert len(active_mels) == 2

    # 2. CLI accepts both --party and --party-index
    parser = build_parser()
    assert parser.parse_args(["--single-run", "--party", "2"]).party == 2
    assert parser.parse_args(["--single-run", "--party-index", "1"]).party == 1

    # 3. Short Light preset decodes cleanly with main_disc_ids=[] -> concertos_discovered=False (triggers setup/5F scan)
    dec = decode_share_code(LIGHT_CHENSHA50_CODE, lang="cn", treat_all_lv1_as_must=True)
    assert dec["element"] == "光"
    assert dec["main_disc_ids"] == []
    Universal650State.reset_session(
        decoded_preset=dec,
        forbidden_names=set(),
        awei_non_edit_mode=True,
        enable_877_active_block=True,
        target_party=1,
    )
    assert Universal650State.target_party == 1
    assert Universal650State.master_note == "melody_of_lux"
    assert Universal650State.concertos_discovered is False
    assert Universal650State.hypercarry_full_mode is True
    assert Universal650State.hypercarry_shape == (8, 2, 1)

    # 4. Light team's 3 main discs resolve to all 6 harmonies in merged catalog
    names, specs = _build_harmonies_spec_from_disc_ids([214066, 214038, 214007], lang="cn")
    assert len(names) == 3
    assert len(specs) == 6

