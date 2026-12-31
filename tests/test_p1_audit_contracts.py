"""P1 Dual-Codebase Consistency Audit TDD Contract Tests.

Locks in the 4 surgical fixes discovered by the zero-context P1 audit:
  1. shop.py: _sync_notes_to_state() never clobbers note_counts to 0 when bag scan failed.
  2. ceiling_core.py: _valuenet_live_bonuses() reads best_alpha from .npz, logs load/failure,
     and checks slot bounds against len(L.roles).
  3. ceiling_core.py: 19F-20F (shop_visits >= 3) stops overriding an unopened Lv.1 must1
     mechanism card with an lv6 span>=2 card so 21/21 completion is protected.
  4. awei_formula.py / value_net.py: offline early_fish_reroll respects ctx.reroll_count < 2
     (1:1 parity with live v1.2.1-reroll-cap2).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import types

import numpy as np
import pytest

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import (
    ActionType,
    DecisionContext,
    DecisionKind,
    DomainAction,
    Observed,
    PotentialCardView,
)
from stellasora_vita.maa_bridge import _ensure_substrate_importable
from stellasora_vita.policy.awei_formula import AweiFormulaPolicy
from stellasora_vita.policy.value_net import ValueNetPolicy, default_valuenet_path
from stellasora_vita.sim.world_model import WorldSimulator

USER_WIND_CODE = "eJyljzEOgzAMRU8SeQ+wE4eE9d6iQ1Wq1KE7U2e3+769A0oUIVmW7/f5s5c555xjTNM96cE+p12T4z7g/2G5e/B7mO4e/h7mewS/h/k+gl+D/z7M/z/MP/8="


def _setup_live() -> None:
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)


def test_shop_sync_notes_does_not_clobber_on_failed_bag_scan() -> None:
    _setup_live()
    from custom.climb_tower.auto_tower_ex import shop as live_shop
    from custom.climb_tower.auto_tower_ex.state import Universal650State

    prev_core = list(Universal650State.core_note_ids)
    prev_counts = dict(Universal650State.note_counts)
    prev_verified = Universal650State.bag_notes_verified
    prev_vids = set(Universal650State.verified_note_ids)
    try:
        Universal650State.core_note_ids = ["风之音", "强攻之音"]
        Universal650State.note_counts = {"风之音": 25, "强攻之音": 18}
        Universal650State.bag_notes_verified = False
        Universal650State.verified_note_ids = set()

        buyer = object.__new__(live_shop.Universal650ShopHandler)
        buyer.bag_notes_verified = False
        buyer.data = types.SimpleNamespace(
            melodies={
                "风之音": types.SimpleNamespace(count=0),
                "强攻之音": types.SimpleNamespace(count=0),
            }
        )

        # Failed bag scan MUST NOT overwrite previously known note counts with 0!
        buyer._sync_notes_to_state()
        assert Universal650State.note_counts == {"风之音": 25, "强攻之音": 18}

        # Verified bag scan SHOULD update note counts cleanly.
        buyer.bag_notes_verified = True
        Universal650State.bag_notes_verified = True
        buyer.data.melodies["风之音"].count = 31
        buyer.data.melodies["强攻之音"].count = 22
        buyer._sync_notes_to_state()
        assert Universal650State.note_counts == {"风之音": 31, "强攻之音": 22}
    finally:
        Universal650State.core_note_ids = prev_core
        Universal650State.note_counts = prev_counts
        Universal650State.bag_notes_verified = prev_verified
        Universal650State.verified_note_ids = prev_vids


def test_live_valuenet_reads_best_alpha_and_logs_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_live()
    from custom.climb_tower.auto_tower_ex import ceiling_core as cc
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code
    from tests.test_awei_and_valuenet import USER_WIND_CODE as VALID_CODE

    decoded = decode_share_code(VALID_CODE, lang="cn", treat_all_lv1_as_must=True)

    # 1. Create two identical .npz copies with different best_alpha (0.25 vs 0.55)
    base_npz = dict(np.load(default_valuenet_path()))
    p_low = tmp_path / "vn_low.npz"
    p_high = tmp_path / "vn_high.npz"
    np.savez_compressed(p_low, **{**base_npz, "best_alpha": np.array([0.25], dtype=np.float32)})
    np.savez_compressed(p_high, **{**base_npz, "best_alpha": np.array([0.55], dtype=np.float32)})

    offers = [
        cc.ScreenOffer(index=0, role="小禾（圣夜）", name="小鬼当家", slot=0, kind="lv6", old_lv=0, new_lv=3, span=3, rarity="common", is_core_pink=False, is_forbidden=False),
        cc.ScreenOffer(index=1, role="小禾（圣夜）", name="铃音满满", slot=0, kind="must1", old_lv=0, new_lv=1, span=1, rarity="common", is_core_pink=False, is_forbidden=False),
    ]

    def _run_with(path_str: str) -> tuple[dict[int, float], float]:
        ledger = cc.CeilingLedger(
            decoded_preset=decoded,
            forbidden_names=frozenset(),
            harmonies_spec=[],
            harmony_weights=[],
            master_note="风之音",
            core_note_ids=("风之音",),
            core_note_freq={"风之音": 1},
            owned_levels={},
            pink_core_count=2,
            note_counts={"风之音": 10},
            coins=500,
            shop_visits=1,
            in_shop=False,
            shop_type="",
            shop_refresh_remaining=2,
            plus3_used=2,
            plus3_reliable=True,
            enhance_plus2_used=0,
            enhance_streak_f=0,
            obs_p=False,
            obs_q=False,
            non_edit_mode=True,
            enable_877_block=True,
            valuenet_weights_path=path_str,
        )
        eng = cc.PotentialEngine(ledger)
        return eng._valuenet_live_bonuses(offers, is_enhance=False, refresh_cost=40, coins_now=500)

    b_low, _ = _run_with(str(p_low))
    b_high, _ = _run_with(str(p_high))
    assert b_low and b_high
    assert abs(b_high[0]) > abs(b_low[0]) or abs(b_high[1]) > abs(b_low[1])

    # 2. Missing .npz path must log a warning (not swallow silently)
    warnings_logged: list[str] = []
    monkeypatch.setattr(cc.logger, "warning", lambda msg, *a, **kw: warnings_logged.append(str(msg)))
    bad_path = str(tmp_path / "does_not_exist.npz")
    b_bad, rr_bad = _run_with(bad_path)
    assert b_bad == {} and rr_bad == 0.0
    assert any("ValueNet" in m for m in warnings_logged)


def test_live_late_game_unopened_must1_not_overridden_by_lv6_span2(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_live()
    from custom.climb_tower.auto_tower_ex import ceiling_core as cc
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code
    from tests.test_awei_and_valuenet import USER_WIND_CODE as VALID_CODE

    decoded = decode_share_code(VALID_CODE, lang="cn", treat_all_lv1_as_must=True)
    offers = [
        cc.ScreenOffer(index=0, role="小禾（圣夜）", name="小鬼当家", slot=0, kind="lv6", old_lv=0, new_lv=2, span=2, rarity="common", is_core_pink=False, is_forbidden=False),
        cc.ScreenOffer(index=1, role="小禾（圣夜）", name="铃音满满", slot=0, kind="must1", old_lv=0, new_lv=1, span=1, rarity="common", is_core_pink=False, is_forbidden=False),
    ]

    def _choose(shop_visits: int) -> cc.ScreenOffer:
        ledger = cc.CeilingLedger(
            decoded_preset=decoded,
            forbidden_names=frozenset(),
            harmonies_spec=[],
            harmony_weights=[],
            master_note="风之音",
            core_note_ids=("风之音",),
            core_note_freq={"风之音": 1},
            owned_levels={},
            pink_core_count=6,
            note_counts={"风之音": 40},
            coins=800,
            shop_visits=shop_visits,
            in_shop=False,
            shop_type="",
            shop_refresh_remaining=1,
            plus3_used=9,
            plus3_reliable=True,
            enhance_plus2_used=3,
            enhance_streak_f=0,
            obs_p=False,
            obs_q=False,
            non_edit_mode=True,
            enable_877_block=True,
            valuenet_weights_path="",
        )
        eng = cc.PotentialEngine(ledger)
        monkeypatch.setattr(eng, "score_offer", lambda off, is_enhance=False: 5.5 if off.kind == "must1" else 4.5)
        chosen, _, _ = eng.choose_on_screen(offers, source="regular", can_refresh=False, refresh_cost=0, coins_now=800)
        assert chosen is not None
        return chosen

    # Early game (shop_visits=0): hard override still prefers lv6 0->2 over must1
    assert _choose(shop_visits=0).kind == "lv6"
    # Late game (shop_visits=3, 19F-20F): must NOT override the winning unopened must1 mechanism card!
    assert _choose(shop_visits=3).kind == "must1"


def test_offline_early_fish_reroll_respects_reroll_count_cap2() -> None:
    cat = GameCatalog()
    sim = WorldSimulator(cat)
    captured: list[DecisionContext] = []

    class Capturer:
        policy_id = "cap"

        def decide(self, ctx: DecisionContext):
            if ctx.kind == DecisionKind.POTENTIAL_PICK and ctx.state.floor <= 8 and not captured:
                captured.append(ctx)
            return AweiFormulaPolicy().decide(ctx)

    sim.run_episode(Capturer(), seed=2026)
    assert captured
    base_ctx = captured[0]

    lv6_card = PotentialCardView(
        slot_index=0,
        potential_id=None,
        raw_name="test_lv6",
        role_slot=0,
        is_special=False,
        is_rare=False,
        is_recommended=True,
        current_level=0,
        target_level=6,
        after_level=1,
    )
    st_early = replace(
        base_ctx.state,
        floor=5,
        coins=replace(base_ctx.state.coins, value=400),
        miracle_h=replace(base_ctx.state.miracle_h, value=2),
    )
    legal = (DomainAction(ActionType.PICK_POTENTIAL, 0), DomainAction(ActionType.REROLL_POTENTIAL))

    ctx_r1 = DecisionContext(
        kind=DecisionKind.POTENTIAL_PICK,
        is_terminal_shop=False,
        state=st_early,
        menu=(lv6_card,),
        legal_actions=legal,
        reroll_cost=40,
        reroll_count=1,
    )
    ctx_r2 = DecisionContext(
        kind=DecisionKind.POTENTIAL_PICK,
        is_terminal_shop=False,
        state=st_early,
        menu=(lv6_card,),
        legal_actions=legal,
        reroll_cost=40,
        reroll_count=2,
    )

    for pol in (AweiFormulaPolicy(enable_877_block=True), ValueNetPolicy()):
        assert pol.decide(ctx_r1).chosen.type == ActionType.REROLL_POTENTIAL
        assert pol.decide(ctx_r2).chosen.type == ActionType.PICK_POTENTIAL


def test_potential_refresh_reclicks_when_first_click_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_live()
    from custom.climb_tower.auto_tower_ex import potential_handler as ph

    clicks: list[tuple[int, int, int, int]] = []
    monkeypatch.setattr(ph.time, "sleep", lambda _s: None)
    monkeypatch.setattr(ph, "click_box_center", lambda _ctx, box: clicks.append(tuple(box)))

    fake_btn = types.SimpleNamespace(hit=True, best_result=types.SimpleNamespace(box=(100, 200, 80, 40)))
    fake_ctx = types.SimpleNamespace(
        tasker=types.SimpleNamespace(stopping=False),
        run_recognition=lambda _name, _img: fake_btn,
    )

    class FakeScreen:
        def __init__(self) -> None:
            self.context = fake_ctx
            self.image = object()

        def screenshot(self) -> None:
            pass

        def get_current_coin(self) -> int:
            # First click is dropped (coin stays 1310); second click succeeds (coin drops to 1270)
            return 1270 if len(clicks) >= 2 else 1310

        def get_select_button(self) -> list[tuple[int, int, int, int]]:
            return [(300, 400, 100, 40)]

    handler = object.__new__(ph.Universal650PriorityHandler)
    handler.screen = FakeScreen()
    handler.data = types.SimpleNamespace(
        current_coin=1310,
        refresh_count=0,
        potentials=[],
        params=types.SimpleNamespace(potential_source="regular"),
    )

    assert handler.refresh() is True
    assert len(clicks) == 2
    assert handler.data.current_coin == 1270
    assert handler.data.refresh_count == 1
