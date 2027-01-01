"""Unit & integration tests for Awei 877 non-edit strategy, RTX 3060 ValueNet, and Maa substrate wiring."""

from __future__ import annotations

from fractions import Fraction

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import (
    ActionType,
    CanonicalRunState,
    DecisionContext,
    DecisionKind,
    DomainAction,
    EnhanceBelief,
    Observed,
    PotentialCardView,
    ShopGoodView,
)
from stellasora_vita.maa_bridge import _ensure_substrate_importable, decode_preset_preview
from stellasora_vita.policy.awei_formula import AweiFormulaPolicy
from stellasora_vita.policy.value_net import ValueNetPolicy, default_valuenet_path

USER_WIND_CODE = "AAAApgAAAIkAAAB7zbAjAAbDiAMMAKGGwAwAtwADQ/8AA0QrAANEOAADRAAAA0PyAANELAA="


def test_decode_preset_treats_all_lv1_as_mechanism_cards() -> None:
    decoded = decode_preset_preview(USER_WIND_CODE, treat_all_lv1_as_must=True)
    t0, t1, t2 = decoded["trekkers"]
    assert t0["lv1_must_have"] == ["鈴音滿滿"]
    assert t0["optionals"] == []
    assert set(t1["lv1_must_have"]) == {"力場牽引", "破陣重擊"}
    cn = decode_preset_preview(USER_WIND_CODE, lang="cn", treat_all_lv1_as_must=True)
    assert cn["trekkers"][0]["lv1_must_have"] == ["铃音满满"]
    assert set(cn["trekkers"][1]["lv1_must_have"]) == {"力场牵引", "破阵重击"}
    assert t1["optionals"] == []
    assert len(t2["lv6_cores"]) == 4
    assert t2["lv1_must_have"] == []


def test_awei_policy_877_active_block_and_anti_overflow_enhancer() -> None:
    pol = AweiFormulaPolicy(enable_877_block=True)

    # 杏子 (role 2) has all 4 Lv.6 cores opened at Lv.5..6 (rem_lv6_gap=2 <= 6, c_2=4 == tau_2-1),
    # while 埃莉诺 (role 1) still has unopened cards -> 877 block must take 1 filler card on 杏子 instead of 40c reroll!
    pots = {
        f"r2_core_{i}": PotentialCardView(0, None, f"r2_core_{i}", 2, False, True, True, 6 if i < 2 else 5, 6, 6 if i < 2 else 5)
        for i in range(4)
    }
    state = CanonicalRunState(
        tower_id=209,
        route_node=30,
        floor=15,
        shop_ordinal=2,
        coins=Observed.read(600),
        potentials=pots,
        special_count=5,
        miracle_h=Observed.carried(10),
        role_preset_targets=((5, 1), (3, 2), (4, 0)),
    )
    offers = (
        PotentialCardView(0, None, "r2_filler_a", 2, False, False, False, 0, 0, 2),
        PotentialCardView(1, None, "r2_filler_b", 2, False, False, False, 0, 0, 1),
        PotentialCardView(2, None, "r2_filler_c", 2, False, False, False, 0, 0, 1),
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
    assert dec.chosen.type == ActionType.PICK_POTENTIAL
    assert dec.chosen.slot_index == 0  # Picks 0->2 877 block card without spending 40c reroll!

    # Enhancer anti-overflow while +2 charges remain: 5->6 > 3->4 > 4->5 > already-opened Lv.1 mechanism card!
    enh_state = CanonicalRunState(
        floor=12,
        shop_ordinal=2,
        coins=Observed.read(500),
        enhance_belief=EnhanceBelief(((1, 1, Fraction(1)),)),  # 4 charges left
    )
    enh_menu = (
        PotentialCardView(0, None, "力场牵引", 1, False, True, True, 1, 1, 2),      # Lv.1 mechanism (du=0)
        PotentialCardView(1, None, "动力增压", 1, False, False, True, 4, 6, 5),     # 4->5 (risks future +2 overflow)
        PotentialCardView(2, None, "战力增幅", 1, False, False, True, 5, 6, 6),     # 5->6 (clears pool!)
    )
    enh_ctx = DecisionContext(
        kind=DecisionKind.ENHANCER_PICK,
        is_terminal_shop=False,
        state=enh_state,
        menu=enh_menu,
        legal_actions=tuple(DomainAction(ActionType.PICK_ENHANCE, i) for i in range(3)),
    )
    enh_dec = pol.decide(enh_ctx)
    assert enh_dec.chosen == DomainAction(ActionType.PICK_ENHANCE, 2)


def test_awei_f5_shop_preserves_restocks_and_blocks_400c_15notes() -> None:
    pol = AweiFormulaPolicy(enable_877_block=True)
    state = CanonicalRunState(
        floor=5,
        shop_ordinal=1,
        coins=Observed.read(1600),
        shop_restocks_left=Observed.read(2),
    )
    shelf = (
        ShopGoodView(0, "note_15", 400, 10, False, None, 90020, 15),
        ShopGoodView(1, "note_15", 320, 8, False, None, 90020, 15),
    )
    ctx = DecisionContext(
        kind=DecisionKind.SHOP_SHELF,
        is_terminal_shop=False,
        state=state,
        menu=shelf,
        legal_actions=(
            DomainAction(ActionType.BUY_GOOD, 0),
            DomainAction(ActionType.BUY_GOOD, 1),
            DomainAction(ActionType.RESTOCK_SHOP),
            DomainAction(ActionType.EXIT_SUBMENU),
        ),
        restock_cost=100,
    )
    dec = pol.decide(ctx)
    # Neither buys 400/320 x15 note packs nor wastes the 2 shop restocks on F5!
    assert dec.chosen == DomainAction(ActionType.EXIT_SUBMENU)


def test_maa_substrate_ceiling_ledger_non_edit_877_and_valuenet() -> None:
    assert default_valuenet_path().is_file(), "Expected trained ValueNet .npz weights to exist"
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger, EconomyEngine, ScreenOffer
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    decoded = decode_share_code(USER_WIND_CODE, lang="cn", treat_all_lv1_as_must=True)
    # 埃莉诺 owns 力场牵引 Lv.1 (still missing 破阵重击); 杏子 owns all 4 Lv.6 cores at Lv.5..6 (c_2=4 == tau-1)
    owned = {
        ("埃莉诺", "力场牵引"): 1,
        ("埃莉诺", "战力增幅"): 6,
        ("埃莉诺", "歼灭余响"): 6,
        ("杏子", "风门障壁"): 6,
        ("杏子", "流速紊乱"): 6,
        ("杏子", "风蚀坏劫"): 5,
        ("杏子", "森林公主的赐福"): 5,
    }
    ledger = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=set(),
        harmonies_spec=[],
        harmony_weights=[],
        master_note="melody_of_ventus",
        core_note_ids=["melody_of_ventus"],
        core_note_freq={"melody_of_ventus": 6},
        owned_levels=owned,
        pink_core_count=5,
        note_counts={"melody_of_ventus": 35},
        coins=520,
        shop_visits=2,
        in_shop=False,
        shop_type="",
        shop_refresh_remaining=2,
        plus3_used=10,
        plus3_reliable=True,
        enhance_plus2_used=3,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
        valuenet_weights_path=str(default_valuenet_path()),
    )

    # 1) Upgrading 力场牵引 1->2 is strictly negative in non_edit_mode!
    r_eli = ledger.role_by_name["埃莉诺"]
    v_upg_mech = ledger.card_transition_value(r_eli, "力场牵引", "must1", 1, 2, is_enhance=False)
    assert v_upg_mech < -1.5

    # 2) 杏子 877 active block on an off-preset card (噬能冲动 0->2) beats 40c rerolling!
    offers = [
        ScreenOffer(0, 2, "杏子", "噬能冲动", 0, 2, 2, "common", False, False, "junk"),
        ScreenOffer(1, 2, "杏子", "借力强速", 0, 1, 1, "common", False, False, "junk"),
        ScreenOffer(2, 2, "杏子", "助推激流", 0, 1, 1, "common", False, False, "junk"),
    ]
    chosen, sc, _ = ledger.pot_engine.choose_on_screen(
        offers,
        source="default",
        can_refresh=True,
        refresh_cost=40,
        coins_now=520,
    )
    assert chosen is not None and chosen.name == "噬能冲动"
    assert sc > 1.0

    # 3) EconomyEngine blocks >180c mid-game enhancer in non_edit_mode
    ee = EconomyEngine(ledger)
    assert ee.should_buy_enhance_step(260, 1000) is False


def test_live_bug_regressions_650_lv6_vs_must1_discount_drink_and_360_reserve() -> None:
    """Regression test for the 4 live-run issues reported by user."""
    from types import SimpleNamespace

    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger, EconomyEngine, ScreenOffer
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    decoded = decode_share_code(USER_WIND_CODE, lang="cn", treat_all_lv1_as_must=True)
    ledger = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=set(),
        harmonies_spec=[],
        harmony_weights=[],
        master_note="melody_of_ventus",
        core_note_ids=["melody_of_ventus"],
        core_note_freq={"melody_of_ventus": 6},
        owned_levels={},
        pink_core_count=1,
        note_counts={},
        coins=480,
        shop_visits=0,
        in_shop=False,
        shop_type="",
        shop_refresh_remaining=2,
        plus3_used=0,
        plus3_reliable=True,
        enhance_plus2_used=0,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
        valuenet_weights_path=str(default_valuenet_path()),
    )

    # Bug 1: 650 gamble event must ALWAYS pick 650 option even in EconomyEngine fallback
    ee0 = EconomyEngine(ledger)
    c650 = SimpleNamespace(text="赌一把", consequence="30%获得650辉光币，70%失去200辉光币")
    c30 = SimpleNamespace(text="稳妥", consequence="获得30辉光币")
    assert ee0.evaluate_event_choices([c30, c650], 480) is c650

    # Bug 2: 0->3 rare Lv.6 core (雪风中的鼓舞) must beat 0->3 Lv.1 mechanism card (铃音满满)
    offs = [
        ScreenOffer(0, 0, "小禾（圣夜）", "铃音满满", 0, 3, 3, "common", False, False, "must1"),
        ScreenOffer(1, 0, "小禾（圣夜）", "雪风中的鼓舞", 0, 3, 3, "rare", False, False, "lv6"),
    ]
    vb, _ = ledger.pot_engine._valuenet_live_bonuses(offs, is_enhance=False, refresh_cost=40, coins_now=280)
    assert set(vb.keys()) == {0, 1}
    chosen, _, _ = ledger.pot_engine.choose_on_screen(
        offs, source="default", can_refresh=True, refresh_cost=40, coins_now=280
    )
    assert chosen is not None and chosen.name == "雪风中的鼓舞"

    # Bug 3 & 4: Discounted drink strictly beats full-price drink; full-price & refresh must reserve 360c for 60+120+180 enhancer!
    shop_ledger = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=set(),
        harmonies_spec=[],
        harmony_weights=[],
        master_note="melody_of_ventus",
        core_note_ids=["melody_of_ventus"],
        core_note_freq={"melody_of_ventus": 6},
        owned_levels={("小禾（圣夜）", "雪风中的鼓舞"): 3, ("小禾（圣夜）", "雪愿拍档"): 2},
        pink_core_count=1,
        note_counts={"melody_of_ventus": 22},
        coins=500,
        shop_visits=1,
        in_shop=True,
        shop_type="regular",
        shop_refresh_remaining=2,
        plus3_used=2,
        plus3_reliable=True,
        enhance_plus2_used=0,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
    )
    ee_shop = EconomyEngine(shop_ledger)
    full_main = SimpleNamespace(internal_name="potential_drink", trekker_specified=True, price=200, bought=False, grid_num=1)
    disc_rand = SimpleNamespace(internal_name="potential_drink", trekker_specified=False, price=160, bought=False, grid_num=2)
    picked_item = ee_shop.select_best_shop_item(
        [full_main, disc_rand], coins_now=500, current_enh_cost=0, can_refresh_later=False
    )
    assert picked_item is disc_rand, "Must buy 160c discounted drink before 200c full-price main drink"

    # Mid-shop (5F/10F/15F) must NEVER buy 200c full-price drink even when wealthy (save coins for 20F)!
    picked_full_rich = ee_shop.select_best_shop_item(
        [full_main], coins_now=1500, current_enh_cost=0, can_refresh_later=False
    )
    assert picked_full_rich is None, "Mid-shop must skip 200c full-price drink to preserve coins for 20F"

    # Mid-shop (F12/F19) must reserve both global shop refreshes for 20F terminal shop!
    f19_ledger = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=set(),
        harmonies_spec=[],
        harmony_weights=[],
        master_note="melody_of_ventus",
        core_note_ids=["melody_of_ventus"],
        core_note_freq={"melody_of_ventus": 6},
        owned_levels={("小禾（圣夜）", "雪风中的鼓舞"): 3, ("小禾（圣夜）", "雪愿拍档"): 2},
        pink_core_count=6,
        note_counts={"melody_of_ventus": 40},
        coins=1500,
        shop_visits=3,
        in_shop=True,
        shop_type="regular",
        shop_refresh_remaining=2,
        plus3_used=10,
        plus3_reliable=True,
        enhance_plus2_used=3,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
    )
    ee_f19 = EconomyEngine(f19_ledger)
    # On 15F (shop 3), allow 1st refresh when wealthy (>=850c, v4.0) and 2 refreshes remain, but ALWAYS protect last refresh for 20F!
    assert ee_f19.should_refresh_shop(
        coins_now=1500, refresh_cost=100, refresh_remaining=2, current_enh_cost=60, f19_refreshes_done=0
    ) is True, "15F with >=850c and 2 refreshes left should use 1 refresh for early discounted drinks"
    assert ee_f19.should_refresh_shop(
        coins_now=1500, refresh_cost=100, refresh_remaining=1, current_enh_cost=60, f19_refreshes_done=1
    ) is False, "15F must NEVER use the last remaining refresh (always keep 1 for 20F)"
    assert ee_f19.should_refresh_shop(
        coins_now=800, refresh_cost=100, refresh_remaining=2, current_enh_cost=60, f19_refreshes_done=0
    ) is False, "15F with <850c must save coins for 20F"
    # On 15F (shop 3), block 200c full-price drink at 1200c (< 950+360+200), but allow when overflowing at 1800c!
    assert ee_f19.select_best_shop_item(
        [full_main], coins_now=1200, current_enh_cost=0, can_refresh_later=False
    ) is None, "15F must hold coins below 20F overflow line (950+360)"
    assert ee_f19.select_best_shop_item(
        [full_main], coins_now=1800, current_enh_cost=0, can_refresh_later=False
    ) is full_main, "15F must allow 200c full-price drink when coins overflow past 20F reserve"

    # On 20F (shop 4), shelf/knapsack must NEVER hoard >360c (260/340/540c enhancer) to skip drinks when cores are unopened!
    f20_ledger = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=set(),
        harmonies_spec=[],
        harmony_weights=[],
        master_note="melody_of_ventus",
        core_note_ids=["melody_of_ventus"],
        core_note_freq={"melody_of_ventus": 6},
        owned_levels={
            ("小禾（圣夜）", "小鬼当家"): 6,
            ("小禾（圣夜）", "雪夜庆典"): 6,
            ("小禾（圣夜）", "雪愿拍档"): 6,
            ("小禾（圣夜）", "飞往天空的心愿"): 6,
            ("小禾（圣夜）", "铃音满满"): 3,
            ("埃莉诺", "动力增压"): 6,
            ("埃莉诺", "歼灭余响"): 4,
            ("埃莉诺", "战力增幅"): 4,
            ("埃莉诺", "力场牵引"): 1,
            ("埃莉诺", "破阵重击"): 1,
            ("杏子", "森林公主的赐福"): 6,
            ("杏子", "风门障壁"): 5,
            ("杏子", "流速紊乱"): 4,
            ("杏子", "风蚀坏劫"): 4,
        },
        pink_core_count=6,
        note_counts={"melody_of_ventus": 40},
        coins=1800,
        shop_visits=4,
        in_shop=True,
        shop_type="final",
        shop_refresh_remaining=0,
        plus3_used=10,
        plus3_reliable=True,
        enhance_plus2_used=4,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
    )
    ee_f20 = EconomyEngine(f20_ledger)
    enh_spent_cap, _ = ee_f20.achievable_enhance_utility(60, 1800, 0.0)
    assert enh_spent_cap == 360, "20F shelf evaluation must cap enhancer reservation at 60+120+180=360c"
    assert ee_f20.select_best_shop_item(
        [disc_rand], coins_now=900, current_enh_cost=60, can_refresh_later=False
    ) is disc_rand, "20F must buy drinks instead of hoarding coins for 260/340/540c enhancer"
    assert ee_f20.should_buy_enhance_step(260, 400) is True, "After shelf shopping, 20F still spends leftover coins on >=260c enhance"

    # Event 103: after 10F (shop_visits >= 2) with >= 1000 coins, preserve notes (+30c) instead of sacrificing 5 random notes for 150c
    ch_sac = SimpleNamespace(text="把它换成币吧。", consequence="消耗5个随机音符，获得150")
    ch_keep = SimpleNamespace(text="拿30币离开", consequence="获得30")
    ev_picked = ee_f19.evaluate_event_choices([ch_sac, ch_keep], coins_now=1200)
    assert ev_picked is ch_keep, "After 10F with >=1000 coins, Event 103 must preserve notes"


def test_v12_early_plus1_reroll_live_and_offline() -> None:
    """TDD regression for v1.2-early-reroll: 1-10F (shop_visits<=1) with coins>=240 and unopened Lv.6
    must reroll instead of settling for 0->1 core open or +1 upgrade (1->2/2->3/3->4)."""
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger, ScreenOffer
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    decoded = decode_share_code(USER_WIND_CODE, lang="cn", treat_all_lv1_as_must=True)
    early_ledger = CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=set(),
        harmonies_spec=[],
        harmony_weights=[],
        master_note="melody_of_ventus",
        core_note_ids=["melody_of_ventus"],
        core_note_freq={"melody_of_ventus": 6},
        owned_levels={("小禾（圣夜）", "雪风中的鼓舞"): 3, ("小禾（圣夜）", "雪愿拍档"): 5},
        pink_core_count=2,
        note_counts={"melody_of_ventus": 22},
        coins=400,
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
    )
    # 3->4 (+1 upgrade) at shop_visits=1 with coins=400 and unopened Lv.6 -> MUST reroll on refresh_count<2!
    offs_upg = [
        ScreenOffer(0, 0, "小禾（圣夜）", "雪风中的鼓舞", 3, 4, 1, "rare", False, False, "lv6"),
    ]
    chosen_upg, _, _ = early_ledger.pot_engine.choose_on_screen(
        offs_upg, source="default", can_refresh=True, refresh_cost=40, coins_now=400, refresh_count=0
    )
    assert chosen_upg is None, "1-10F with >=240c and unopened Lv.6 must reroll 3->4 (+1) on refresh_count=0"

    # Once refresh_count >= 2 on the same screen, must STOP forcing early_fish_reroll to prevent 8x coin burn!
    chosen_upg_capped, _, _ = early_ledger.pot_engine.choose_on_screen(
        offs_upg, source="default", can_refresh=True, refresh_cost=40, coins_now=400, refresh_count=2
    )
    assert chosen_upg_capped is not None and chosen_upg_capped.name == "雪风中的鼓舞", (
        "Must cap early_fish_reroll at 2 rerolls per screen to prevent burning 320c on one screen"
    )

    # 5->6 finish MUST NOT be forced to reroll!
    offs_fin6 = [
        ScreenOffer(0, 0, "小禾（圣夜）", "雪愿拍档", 5, 6, 1, "common", False, False, "lv6"),
    ]
    chosen_fin6, _, _ = early_ledger.pot_engine.choose_on_screen(
        offs_fin6, source="default", can_refresh=True, refresh_cost=40, coins_now=400
    )
    assert chosen_fin6 is not None and chosen_fin6.name == "雪愿拍档", "Must NOT reroll a 5->6 core finish"


def test_valuenet_policy_runs_cleanly_in_world_simulator() -> None:
    cat = GameCatalog()
    from stellasora_vita.sim.world_model import WorldSimulator

    sim = WorldSimulator(cat)
    pol = ValueNetPolicy()
    ep = sim.run_episode(pol, seed=2026)
    assert ep.native_effective_grabs >= 55
    assert ep.final_build_score >= 7500


def test_valuenet_v8_aux_dynamic_conditioning_dual_parity() -> None:
    """v8.0 契约：离线 NumpyValueMLP 与实机 ceiling_core 必须共享同一套 w_aux 动态条件化权重与逻辑。"""
    from pathlib import Path
    import numpy as np
    from custom.climb_tower.auto_tower_ex import ceiling_core as cc
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code
    from stellasora_vita.policy.value_net import NumpyValueMLP

    model_path = Path(__file__).resolve().parents[1] / "data" / "models" / "awei_valuenet_v1.npz"
    mlp = NumpyValueMLP(model_path)
    assert mlp.w_aux is not None and mlp.b_aux is not None
    assert mlp.w_aux.shape == (3, mlp.w2.shape[0])
    assert abs(mlp.best_alpha - 0.50) < 1e-6

    rng = np.random.default_rng(42)
    X = rng.normal(size=(5, mlp.x_mean.shape[0])).astype(np.float32)
    main_pred, aux_pred = mlp.predict_batch_with_aux(X)
    assert main_pred.shape == (5, 3)
    assert aux_pred.shape == (5, 3)
    assert np.all(np.isfinite(main_pred)) and np.all(np.isfinite(aux_pred))
    # aux_pred[:, 1] (P_AllOpen) and aux_pred[:, 2] (P_R9000) are sigmoid probabilities in [0, 1]
    assert np.all((aux_pred[:, 1] >= 0.0) & (aux_pred[:, 1] <= 1.0))
    assert np.all((aux_pred[:, 2] >= 0.0) & (aux_pred[:, 2] <= 1.0))

    # 校验实机 _valuenet_live_bonuses：POTENTIAL_PICK(is_enhance=False) 启用 w_aux 后与关闭 w_aux 存在明确差异，
    # 而 ENHANCER_PICK(is_enhance=True) 不叠加 w_aux（保持 delta == 0）。
    decoded = decode_share_code(USER_WIND_CODE, lang="cn", treat_all_lv1_as_must=True)
    ledger = cc.CeilingLedger(
        decoded_preset=decoded,
        forbidden_names=set(),
        harmonies_spec=[],
        harmony_weights=[],
        master_note="melody_of_ventus",
        core_note_ids=["melody_of_ventus"],
        core_note_freq={"melody_of_ventus": 6},
        owned_levels={("小禾（圣夜）", "雪风中的鼓舞"): 2, ("小禾（圣夜）", "雪愿拍档"): 4},
        pink_core_count=2,
        note_counts={"melody_of_ventus": 35},
        coins=320,
        shop_visits=2,
        in_shop=False,
        shop_type="",
        shop_refresh_remaining=2,
        plus3_used=4,
        plus3_reliable=True,
        enhance_plus2_used=1,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
        valuenet_weights_path=str(model_path),
    )
    offs = [
        cc.ScreenOffer(0, 0, "小禾（圣夜）", "雪风中的鼓舞", 2, 3, 1, "common", False, False, "lv6"),
        cc.ScreenOffer(1, 0, "小禾（圣夜）", "雪愿拍档", 4, 6, 2, "rare", False, False, "lv6"),
    ]
    b_pot_with_aux, r_pot_with_aux = ledger.pot_engine._valuenet_live_bonuses(
        offs, is_enhance=False, refresh_cost=40, coins_now=320
    )
    b_enh_with_aux, _ = ledger.pot_engine._valuenet_live_bonuses(
        offs, is_enhance=True, refresh_cost=40, coins_now=320
    )
    assert len(b_pot_with_aux) == 2

    # 定位缓存中的 live model dict，验证 best_alpha==0.50 且 w_aux 存在，并对比关闭 w_aux 的输出
    cached_entries = [v for v in cc._LIVE_VALUENET_CACHE.values() if isinstance(v, dict) and v.get("w_aux") is not None]
    assert cached_entries, "Live ValueNet cache must contain w_aux"
    live_model = cached_entries[-1]
    assert abs(float(live_model["best_alpha"]) - 0.50) < 1e-6

    orig_w_aux = live_model["w_aux"]
    try:
        live_model["w_aux"] = None
        b_pot_no_aux, _ = ledger.pot_engine._valuenet_live_bonuses(
            offs, is_enhance=False, refresh_cost=40, coins_now=320
        )
        b_enh_no_aux, _ = ledger.pot_engine._valuenet_live_bonuses(
            offs, is_enhance=True, refresh_cost=40, coins_now=320
        )
    finally:
        live_model["w_aux"] = orig_w_aux

    assert b_pot_with_aux != b_pot_no_aux, "POTENTIAL_PICK must reflect v8.0 w_aux dynamic conditioning"
    assert b_enh_with_aux == b_enh_no_aux, "ENHANCER_PICK must not apply w_aux conditioning"

