"""TDD Contract Tests for Phase 3 Economy & Mixed-Disc Robustness (Dual-Codebase).

Locks in 3 principled improvements verified on both 8-team standard CRN and mixed-disc stress tests:
  1. Dead-concerto pruning: off-element concerto tiers requiring an element note unobtainable in the
     current tower yield 0 bottleneck progress in BOTH offline ``awei_formula.py`` and live ``ceiling_core.py``.
  2. Rainbow 9000 half-price 45c note rescue: when projected terminal score < 9050, buy 45c 5-note
     packs (+75 pts / 45c = 1.67 pts/c) even if cur_cnt >= 30.
  3. 15F 200c full-price drink reserve guard: when projected score < 9150 on 15F (shop 3), raise
     the 200c full-price drink reserve by +350c in BOTH offline and live to protect 20F notes/drinks.
"""

from __future__ import annotations

import types
from pathlib import Path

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
from stellasora_vita.maa_bridge import _ensure_substrate_importable
from stellasora_vita.policy.awei_formula import AweiFormulaPolicy

LIGHT_CHENSHA50_CODE = "AAAAogAAAHMAAABrzbADbYbBgAAMAGwAAAAA"


def _setup_live() -> None:
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)


def test_offline_dead_concerto_pruning_ignores_unobtainable_element_tier() -> None:
    pol = AweiFormulaPolicy(enable_877_block=True)
    # Light/Earth tower (group 1) only has 90022 (Light) and 90021 (Earth) in state.notes;
    # Fire note 90019 is NOT obtainable in this tower!
    dead_fire_goal = ConcertoGoal(
        group_id=999,
        current_level=0,
        thresholds_by_level=({90019: 15, 90011: 15}, {90019: 30, 90011: 30}),
    )
    notes = {nid: Observed.read(10) for nid in (90011, 90012, 90013, 90014, 90015, 90016, 90017, 90021, 90022)}
    state = CanonicalRunState(
        tower_id=109,
        floor=12,
        shop_ordinal=2,
        notes=notes,
        concerto_goals=(dead_fire_goal,),
    )
    dl, _raw, def_cov = pol._note_evaluation(state, 90011, 5)
    assert dl == 0.0, f"Expected 0.0 progress on unreachable off-element concerto, got {dl}"
    assert def_cov == 0, f"Expected 0 deficit_covered on unreachable off-element concerto, got {def_cov}"


def test_live_dead_concerto_pruning_ignores_unreachable_off_element_tier() -> None:
    _setup_live()
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger, EconomyEngine
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    decoded = decode_share_code(LIGHT_CHENSHA50_CODE, lang="cn", treat_all_lv1_as_must=True)
    # Off-element Fire concerto requiring melody_of_ignis: 30 (unreachable in Light/Earth tower even with +15 edit!)
    dead_harmonies = [
        ("死火协奏", [(1, {"melody_of_ignis": 20, "melody_of_pummel": 20}), (2, {"melody_of_ignis": 35, "melody_of_pummel": 35})]),
    ]
    ledger = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=frozenset(),
        harmonies_spec=dead_harmonies,
        harmony_weights=[2],
        master_note="melody_of_lux",
        core_note_ids=("melody_of_lux", "melody_of_pummel"),
        core_note_freq={"melody_of_lux": 1, "melody_of_pummel": 1},
        owned_levels={},
        pink_core_count=3,
        note_counts={"melody_of_lux": 20, "melody_of_pummel": 10, "melody_of_ignis": 0},
        coins=800,
        shop_visits=2,
        in_shop=True,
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
    econ = EconomyEngine(ledger)
    proj = {"melody_of_lux": 35.0, "melody_of_pummel": 18.0, "melody_of_ignis": 0.0}
    gain = econ._smooth_threshold_progress_gain(proj, "melody_of_pummel", 5.0, horizon=18.0, edit_slack=10.0)
    assert gain == 0.0, f"Expected 0.0 smooth gain for dead off-element concerto, got {gain}"


def test_offline_rainbow_rescue_buys_45c_half_price_note_when_proj_below_9000() -> None:
    pol = AweiFormulaPolicy(enable_877_block=True)
    # Low projected score (< 8600, e.g. mixed-disc board) and cur_cnt=35 (>= 30!)
    notes = {90011: Observed.read(35), 90022: Observed.read(35)}
    state = CanonicalRunState(
        tower_id=109,
        floor=15,
        shop_ordinal=3,
        coins=Observed.read(900),
        notes=notes,
        special_count=5,
        role_preset_targets=((5, 1), (3, 1), (2, 1)),
    )
    shelf = (ShopGoodView(0, "note_5", 45, 5, False, None, 90011, 5),)
    ctx = DecisionContext(
        kind=DecisionKind.SHOP_SHELF,
        is_terminal_shop=False,
        state=state,
        menu=shelf,
        legal_actions=(DomainAction(ActionType.BUY_GOOD, 0), DomainAction(ActionType.EXIT_SUBMENU)),
    )
    dec = pol.decide(ctx)
    assert dec.chosen == DomainAction(ActionType.BUY_GOOD, 0)


def test_live_15f_200c_drink_reserve_protects_20f_notes_when_rainbow_not_secured() -> None:
    _setup_live()
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger, EconomyEngine
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    decoded = decode_share_code(LIGHT_CHENSHA50_CODE, lang="cn", treat_all_lv1_as_must=True)
    # At 15F (shop_visits=3), low score (projected < 9150), coins=1550:
    # Old f20_reserve=950 + enh=360 = 1310 -> 1550-200=1350 >= 1310 WOULD buy 200c drink.
    # With +350c Rainbow protection (1660), MUST skip 200c drink to protect 20F notes/drinks!
    ledger = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=frozenset(),
        harmonies_spec=[],
        harmony_weights=[],
        master_note="melody_of_lux",
        core_note_ids=("melody_of_lux",),
        core_note_freq={"melody_of_lux": 6},
        owned_levels={("尘沙（源初）", "裁光折跃"): 4, ("尘沙（源初）", "觉悟·极闪"): 4},
        pink_core_count=4,
        note_counts={"melody_of_lux": 25},
        coins=1550,
        shop_visits=3,
        in_shop=True,
        shop_type="normal",
        shop_refresh_remaining=2,
        plus3_used=8,
        plus3_reliable=True,
        enhance_plus2_used=2,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
    )
    assert ledger.projected_build_score < 9150
    econ = EconomyEngine(ledger)
    full_drink = types.SimpleNamespace(internal_name="potential_drink", price=200, bought=False, trekker_specified=False)
    best = econ.select_best_shop_item(
        [full_drink],
        coins_now=1550,
        current_enh_cost=60,
        can_refresh_later=False,
        refresh_cost=100,
        f19_refreshes_done=0,
    )
    assert best is None, f"Expected 15F to skip 200c full-price drink when projected_build_score < 9150, got {best}"


def test_cli_team_shortcut_resolves_all_six_slots(tmp_path: Path) -> None:
    from stellasora_vita.cli import build_parser, resolve_team_shortcut

    expected = [
        ("光", 1),
        ("地", 2),
        ("水", 3),
        ("風", 4),
        ("火", 5),
        ("暗", 6),
    ]
    # A clean checkout must not depend on a player's private teams.toml.
    teams = tmp_path / "teams.toml"
    teams.write_text("".join(
        f'[teams.slot{slot}]\naliases = ["{alias}"]\nparty_index = {slot}\n'
        f'preset_code = "{"A" * 32}{slot}"\ndesc = "{alias}隊"\n'
        for alias, slot in expected
    ), encoding="utf-8")
    for alias, exp_party in expected:
        code, party, desc = resolve_team_shortcut(alias, teams)
        assert party == exp_party
        assert code == "A" * 32 + str(exp_party)
        assert desc == alias + "隊"
    parser = build_parser()
    assert parser.parse_args(["--single-run", "--team", "火"]).team == "火"


def test_live_shop_bag_scan_filters_unobtainable_off_element_notes() -> None:
    """水风塔带了地属性混搭秘纹（含 melody_of_terra）时，背包扫描与核验不得把塔外音符送去 scan_melody_counts 导致停机。"""
    _setup_live()
    from custom.climb_tower.auto_tower_ex.shop import (
        Universal650ShopHandler,
        _filter_scannable_core_notes,
        _is_note_obtainable_in_current_tower,
    )
    from custom.climb_tower.auto_tower_ex.state import Universal650State

    assert _is_note_obtainable_in_current_tower("melody_of_aqua", "melody_of_aqua") is True
    assert _is_note_obtainable_in_current_tower("melody_of_ventus", "melody_of_aqua") is True
    assert _is_note_obtainable_in_current_tower("melody_of_skill", "melody_of_aqua") is True
    assert _is_note_obtainable_in_current_tower("melody_of_terra", "melody_of_aqua") is False
    assert _is_note_obtainable_in_current_tower("melody_of_lux", "melody_of_aqua") is False

    filtered = _filter_scannable_core_notes(
        ["melody_of_terra", "melody_of_skill", "melody_of_ult", "melody_of_aqua"],
        "melody_of_aqua",
    )
    assert filtered == ["melody_of_skill", "melody_of_ult", "melody_of_aqua"]

    old_master = Universal650State.master_note
    old_core = list(Universal650State.core_note_ids)
    old_spec = list(Universal650State.harmonies_spec)
    old_verified = Universal650State.bag_notes_verified
    old_decoded = dict(Universal650State.decoded_preset or {})
    try:
        # 真实场景：混搭秘纹后 set_discovered_concertos 会把 master_note 覆盖成高频通用音符 melody_of_skill，
        # 真正标识当前属性塔的是 decoded_preset["master_melody"] == "melody_of_aqua"！
        Universal650State.decoded_preset = {"master_melody": "melody_of_aqua"}
        Universal650State.master_note = "melody_of_skill"
        Universal650State.core_note_ids = ["melody_of_terra", "melody_of_skill", "melody_of_ult"]
        Universal650State.harmonies_spec = [
            ("h1", 1, {"melody_of_terra": 10}),
            ("h2", 1, {"melody_of_skill": 10}),
            ("h3", 1, {"melody_of_ult": 10}),
        ]
        m_terra = types.SimpleNamespace(required_count=0)
        m_skill = types.SimpleNamespace(required_count=0)
        m_ult = types.SimpleNamespace(required_count=0)

        class _FakeMelodies(dict):
            def update_from_count_dict(self, d):
                self._updated = dict(d)

        melodies = _FakeMelodies(
            {
                "melody_of_terra": m_terra,
                "melody_of_skill": m_skill,
                "melody_of_ult": m_ult,
            }
        )
        handler = object.__new__(Universal650ShopHandler)
        handler.data = types.SimpleNamespace(melodies=melodies)
        handler.bag_notes_verified = False

        handler._activate_discovered_melodies_in_context(
            {"melody_of_skill": 6, "melody_of_ult": 9, "melody_of_aqua": 10}
        )
        assert Universal650State.bag_notes_verified is True
        assert handler.bag_notes_verified is True
        assert m_terra.required_count == 0
        assert m_skill.required_count == 75
        assert m_ult.required_count == 75
    finally:
        Universal650State.master_note = old_master
        Universal650State.core_note_ids = old_core
        Universal650State.harmonies_spec = old_spec
        Universal650State.bag_notes_verified = old_verified
        Universal650State.decoded_preset = old_decoded


def test_dual_near_threshold_concerto_focus_prefers_closer_tier() -> None:
    """双端契约测试：临门一脚协奏聚焦（tot_def <= 15 严格优于远期分散协奏）。"""
    # 1) Offline AweiFormulaPolicy._note_evaluation
    pol = AweiFormulaPolicy(enable_877_block=True)
    # Goal A (near threshold): needs note 90011:30, currently 20 -> tot_def = 10 <= 15
    # Goal B (far threshold): needs note 90012:30 + 90013:30, currently 20 and 15 -> tot_def = 25 > 15
    goal_near = ConcertoGoal(
        group_id=40001,
        current_level=0,
        thresholds_by_level=({90011: 30},),
    )
    goal_far = ConcertoGoal(
        group_id=40002,
        current_level=0,
        thresholds_by_level=({90012: 30, 90013: 30},),
    )
    st = CanonicalRunState(
        tower_id=309,
        floor=10,
        shop_ordinal=2,
        coins=Observed.read(900),
        notes={
            90011: Observed.read(20),
            90012: Observed.read(20),
            90013: Observed.read(15),
        },
        concerto_goals=(goal_near, goal_far),
    )
    dl_near, _, _ = pol._note_evaluation(st, 90011, 5)
    dl_far, _, _ = pol._note_evaluation(st, 90012, 5)
    # Near-threshold focus boost must make dl_near >= 3.0x dl_far (previously ~2.08x)
    assert dl_near > dl_far * 3.0, f"Expected strong near-threshold focus boost: near={dl_near:.3f}, far={dl_far:.3f}"

    # 2) Live ceiling_core._smooth_threshold_progress_gain
    _setup_live()
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger, EconomyEngine
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    decoded = decode_share_code(LIGHT_CHENSHA50_CODE, lang="cn", treat_all_lv1_as_must=True)
    ledger = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=frozenset(),
        harmonies_spec=[
            ("near_h", [(1, {"melody_of_skill": 30})]),
            ("far_h", [(1, {"melody_of_ult": 30, "melody_of_burst": 30})]),
        ],
        harmony_weights=[2, 2],
        master_note="melody_of_lux",
        core_note_ids=("melody_of_skill", "melody_of_ult", "melody_of_burst"),
        core_note_freq={"melody_of_skill": 1, "melody_of_ult": 1, "melody_of_burst": 1},
        owned_levels={},
        pink_core_count=3,
        note_counts={"melody_of_skill": 20, "melody_of_ult": 20, "melody_of_burst": 15},
        coins=900,
        shop_visits=2,
        in_shop=True,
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
    econ = EconomyEngine(ledger)
    g_near = econ._smooth_threshold_progress_gain(
        {"melody_of_skill": 20.0, "melody_of_ult": 20.0, "melody_of_burst": 15.0},
        "melody_of_skill",
        5.0,
        horizon=40.0,
        edit_slack=0.0,
    )
    g_far = econ._smooth_threshold_progress_gain(
        {"melody_of_skill": 20.0, "melody_of_ult": 20.0, "melody_of_burst": 15.0},
        "melody_of_ult",
        5.0,
        horizon=40.0,
        edit_slack=0.0,
    )
    assert g_near > g_far * 1.45, f"Expected live near-threshold focus boost: near={g_near:.3f}, far={g_far:.3f}"


def test_dual_f15_restock_850c_and_320c_note15_high_breakthrough() -> None:
    """v4.0 双端契约测试：15F 余额 900c(>=850) 且余 2 次刷新时允许提前刷新；8 折 320c 15-note 高突破放行。"""
    # 1) Offline F15 restock at 900c (< 1200, >= 850)
    pol = AweiFormulaPolicy(enable_877_block=True)
    st_f15 = CanonicalRunState(
        tower_id=309,
        floor=19,
        shop_ordinal=3,
        coins=Observed.read(900),
        shop_restocks_left=Observed.read(2),
        role_preset_targets=((4, 0), (4, 0), (5, 0)),
    )
    ctx_restock = DecisionContext(
        kind=DecisionKind.SHOP_SHELF,
        is_terminal_shop=False,
        state=st_f15,
        menu=(),
        legal_actions=(DomainAction(ActionType.RESTOCK_SHOP), DomainAction(ActionType.EXIT_SUBMENU)),
        restock_cost=100,
    )
    dec = pol.decide(ctx_restock)
    assert dec.chosen == DomainAction(ActionType.RESTOCK_SHOP), f"Expected F15 restock at 900c, got {dec.chosen}"

    # 2) Live F15 should_refresh_shop at 900c (< 1200, >= 850)
    _setup_live()
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger, EconomyEngine
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    decoded = decode_share_code(LIGHT_CHENSHA50_CODE, lang="cn", treat_all_lv1_as_must=True)
    ledger = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=frozenset(),
        harmonies_spec=[("h1", [(1, {"melody_of_lux": 15}), (2, {"melody_of_lux": 30})])],
        harmony_weights=[2],
        master_note="melody_of_lux",
        core_note_ids=("melody_of_lux",),
        core_note_freq={"melody_of_lux": 2},
        owned_levels={},
        pink_core_count=4,
        note_counts={"melody_of_lux": 10},
        coins=900,
        shop_visits=3,
        in_shop=True,
        shop_type="normal",
        shop_refresh_remaining=2,
        plus3_used=6,
        plus3_reliable=True,
        enhance_plus2_used=2,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
    )
    econ = EconomyEngine(ledger)
    assert econ.should_refresh_shop(
        coins_now=900,
        refresh_cost=100,
        refresh_remaining=2,
        current_enh_cost=60,
        f19_refreshes_done=0,
    ) is True

    # 3) Offline 320c note_15: blocked when low dl (< 1.8), allowed when high breakthrough (dl >= 1.8), 400c always blocked
    goal_hi = ConcertoGoal(
        group_id=41001,
        current_level=1,
        thresholds_by_level=({90011: 15}, {90011: 30}),
    )
    goal_hi2 = ConcertoGoal(
        group_id=41002,
        current_level=0,
        thresholds_by_level=({90011: 25},),
    )
    st_320_hi = CanonicalRunState(
        tower_id=309,
        floor=19,
        shop_ordinal=3,
        coins=Observed.read(1400),
        notes={90011: Observed.read(16)},
        concerto_goals=(goal_hi, goal_hi2),
        role_preset_targets=((4, 0), (4, 0), (5, 0)),
    )
    good_320 = ShopGoodView(
        slot_index=0, kind="note_15", price=320, discount_tier=8, sold_out=False, note_id=90011, note_count=15,
    )
    good_400 = ShopGoodView(
        slot_index=1, kind="note_15", price=400, discount_tier=10, sold_out=False, note_id=90011, note_count=15,
    )
    ctx_320_hi = DecisionContext(
        kind=DecisionKind.SHOP_SHELF,
        is_terminal_shop=False,
        state=st_320_hi,
        menu=(good_320, good_400),
        legal_actions=(
            DomainAction(ActionType.BUY_GOOD, 0),
            DomainAction(ActionType.BUY_GOOD, 1),
            DomainAction(ActionType.EXIT_SUBMENU),
        ),
    )
    dec_hi = pol.decide(ctx_320_hi)
    assert dec_hi.chosen == DomainAction(ActionType.BUY_GOOD, 0), f"Expected 320c high-breakthrough buy, got {dec_hi.chosen}"
    assert all(b.action != DomainAction(ActionType.BUY_GOOD, 1) for b in dec_hi.ranked), "400c note_15 must remain banned"

    st_320_lo = CanonicalRunState(
        tower_id=309,
        floor=19,
        shop_ordinal=3,
        coins=Observed.read(1400),
        notes={90011: Observed.read(0)},
        concerto_goals=(goal_hi,),
        role_preset_targets=((4, 0), (4, 0), (5, 0)),
    )
    ctx_320_lo = DecisionContext(
        kind=DecisionKind.SHOP_SHELF,
        is_terminal_shop=False,
        state=st_320_lo,
        menu=(good_320,),
        legal_actions=(DomainAction(ActionType.BUY_GOOD, 0), DomainAction(ActionType.EXIT_SUBMENU)),
    )
    dec_lo = pol.decide(ctx_320_lo)
    assert dec_lo.chosen == DomainAction(ActionType.EXIT_SUBMENU), f"Expected 320c low-dl skip, got {dec_lo.chosen}"

    # 4) Live score_shop_item: 400c always -1.0; 320c blocked on low val, allowed on high multi-tier breakthrough
    class _FakeItem:
        def __init__(self, name: str, qty: int, price: int):
            self.internal_name = name
            self.quantity = qty
            self.price = price
            self.bought = False
            self.trekker_specified = False

    assert econ.score_shop_item(_FakeItem("melody_of_lux", 15, 400), coins_now=1200) < 0.0
    ledger_hi = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=frozenset(),
        harmonies_spec=[
            ("h1", [(1, {"melody_of_lux": 15}), (2, {"melody_of_lux": 30})]),
            ("h2", [(1, {"melody_of_lux": 25})]),
        ],
        harmony_weights=[2, 2],
        master_note="melody_of_lux",
        core_note_ids=("melody_of_lux",),
        core_note_freq={"melody_of_lux": 3},
        owned_levels={},
        pink_core_count=4,
        note_counts={"melody_of_lux": 16},
        coins=1200,
        shop_visits=3,
        in_shop=True,
        shop_type="normal",
        shop_refresh_remaining=2,
        plus3_used=6,
        plus3_reliable=True,
        enhance_plus2_used=2,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
    )
    econ_hi = EconomyEngine(ledger_hi)
    assert econ_hi.score_shop_item(_FakeItem("melody_of_lux", 15, 320), coins_now=1200) > 0.0
    assert econ_hi.score_shop_item(_FakeItem("melody_of_lux", 15, 400), coins_now=1200) < 0.0
    assert econ.score_shop_item(_FakeItem("melody_of_lux", 15, 320), coins_now=1200) < 0.0

    # 5) Live dead off-element concerto pruning in _note_pack_concerto_dl:
    # Unobtainable melody_of_ignis in a Lux tower must NOT inflate dl to falsely unblock 320c note_15!
    ledger_dead = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=frozenset(),
        harmonies_spec=[
            ("dead_h1", [(1, {"melody_of_skill": 25, "melody_of_ignis": 10})]),
            ("dead_h2", [(1, {"melody_of_skill": 25, "melody_of_ignis": 10})]),
        ],
        harmony_weights=[2, 2],
        master_note="melody_of_lux",
        core_note_ids=("melody_of_skill", "melody_of_ignis"),
        core_note_freq={"melody_of_skill": 2, "melody_of_ignis": 2},
        owned_levels={},
        pink_core_count=4,
        note_counts={"melody_of_skill": 15, "melody_of_ignis": 0},
        coins=1200,
        shop_visits=3,
        in_shop=True,
        shop_type="normal",
        shop_refresh_remaining=2,
        plus3_used=6,
        plus3_reliable=True,
        enhance_plus2_used=2,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
    )
    econ_dead = EconomyEngine(ledger_dead)
    assert econ_dead._note_pack_concerto_dl("melody_of_skill", 15) == 0.0
    assert econ_dead.score_shop_item(_FakeItem("melody_of_skill", 15, 320), coins_now=1200) < 0.0


def test_dual_midgame_shop_drink_valuenet_expectimax_safe_guard() -> None:
    """v6.0 双端契约测试：中盘商店特饮 1-Step ValueNet-Leaf Bellman 融合（A2_Safe）+ 未开核 100c 半价特饮保护。"""
    from stellasora_vita.policy.value_net import ValueNetPolicy

    # 1) Offline ValueNetPolicy: 160c drink uses ΔV_net, 100c drink with unopened>0 is protected, note pack untouched
    vn_pol = ValueNetPolicy("data/models/awei_valuenet_v1.npz")
    st_mid = CanonicalRunState(
        tower_id=309,
        floor=14,
        shop_ordinal=2,
        coins=Observed.read(900),
        shop_restocks_left=Observed.read(2),
        notes={90011: Observed.read(15)},
        role_preset_targets=((4, 0), (4, 0), (5, 0)),
    )
    g_drink_160 = ShopGoodView(
        slot_index=0, kind="drink_random", price=160, discount_tier=8, sold_out=False,
    )
    g_drink_100 = ShopGoodView(
        slot_index=1, kind="drink_main", price=100, discount_tier=5, sold_out=False,
    )
    g_note_45 = ShopGoodView(
        slot_index=2, kind="note_5", price=45, discount_tier=5, sold_out=False, note_id=90011, note_count=5,
    )
    ctx_shelf = DecisionContext(
        kind=DecisionKind.SHOP_SHELF,
        is_terminal_shop=False,
        state=st_mid,
        menu=(g_drink_160, g_drink_100, g_note_45),
        legal_actions=(
            DomainAction(ActionType.BUY_GOOD, 0),
            DomainAction(ActionType.BUY_GOOD, 1),
            DomainAction(ActionType.BUY_GOOD, 2),
            DomainAction(ActionType.EXIT_SUBMENU),
        ),
    )
    dec = vn_pol.decide(ctx_shelf)
    by_slot = {b.action.slot_index: b for b in dec.ranked if b.action.type == ActionType.BUY_GOOD}
    # 160c drink must be rescored by ValueNet (either tagged with ΔV_net or filtered out if negative)
    if 0 in by_slot:
        assert "ΔV_net=" in by_slot[0].reason, f"Expected ValueNet rescoring on 160c drink, got {by_slot[0].reason}"
    # 100c main drink with unopened>0 must be protected (kept without ΔV_net suppression)
    assert 1 in by_slot and "ΔV_net=" not in by_slot[1].reason, f"100c drink with unopened>0 must be protected: {by_slot.get(1)}"
    # Note pack must stay pure white-box (untouched by ValueNet)
    if 2 in by_slot:
        assert "ΔV_net=" not in by_slot[2].reason, f"Note pack must stay untouched: {by_slot[2].reason}"

    # 2) Live EconomyEngine.score_shop_item: 160c drink adjusts with ValueNet, 100c drink with unopened>0 stays identical
    _setup_live()
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger, EconomyEngine
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    decoded = decode_share_code(LIGHT_CHENSHA50_CODE, lang="cn", treat_all_lv1_as_must=True)

    def _make_econ(vn_path: str | None) -> EconomyEngine:
        ldg = CeilingLedger(
            decoded_preset=decoded,
            forbidden_names=frozenset(),
            harmonies_spec=[("h1", [(1, {"melody_of_lux": 15})])],
            harmony_weights=[2],
            master_note="melody_of_lux",
            core_note_ids=("melody_of_lux",),
            core_note_freq={"melody_of_lux": 2},
            owned_levels={},
            pink_core_count=4,
            note_counts={"melody_of_lux": 10},
            coins=900,
            shop_visits=2,
            in_shop=True,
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
            valuenet_weights_path=vn_path,
        )
        return EconomyEngine(ldg)

    class _FakeDrink:
        def __init__(self, price: int, is_spec: bool):
            self.internal_name = "potential_drink"
            self.quantity = 1
            self.price = price
            self.bought = False
            self.trekker_specified = is_spec

    e_wb = _make_econ(None)
    e_vn = _make_econ("data/models/awei_valuenet_v1.npz")
    s100_wb = e_wb.score_shop_item(_FakeDrink(100, True), coins_now=900)
    s100_vn = e_vn.score_shop_item(_FakeDrink(100, True), coins_now=900)
    assert s100_wb == s100_vn, f"Live 100c drink with unopened>0 must be protected: wb={s100_wb}, vn={s100_vn}"

    s160_wb = e_wb.score_shop_item(_FakeDrink(160, False), coins_now=900)
    s160_vn = e_vn.score_shop_item(_FakeDrink(160, False), coins_now=900)
    assert s160_wb != s160_vn, f"Live 160c drink must include ValueNet-Leaf Bellman adjustment: wb={s160_wb}, vn={s160_vn}"

    # 3) Live terminal shop (shop_visits == 4) must bypass ValueNet drink adjustment
    e_vn_f20 = _make_econ("data/models/awei_valuenet_v1.npz")
    e_vn_f20.ledger.shop_visits = 4
    e_wb_f20 = _make_econ(None)
    e_wb_f20.ledger.shop_visits = 4
    assert e_wb_f20.score_shop_item(_FakeDrink(160, False), coins_now=900) == e_vn_f20.score_shop_item(
        _FakeDrink(160, False), coins_now=900
    ), "Terminal 20F shop drinks must bypass mid-game ValueNet adjustment"




