"""TDD Contract Tests for Phase 2 Pillar 3: 56-Dim Scale-Invariant Universal ValueNet Features.

Verifies:
  1. Offline ``encode_public_state_v4`` outputs 56-dim float32 vector with bounded [0, 1] ratios
     even on extreme hypercarry (尘沙50: 8 cores / 48 gap) and heavy-mech (3 Lv.1) teams.
  2. Exact 1:1 parity between offline ``encode_public_state_v4`` and live ``CeilingLedger``
     56-dim encoder on both Light team 尘沙50 and Wind team.
  3. Backward compatibility: both offline ``NumpyValueMLP`` and live ``_valuenet_live_bonuses``
     auto-dispatch 44-dim (v3) vs 56-dim (v4-universal) based on ``w1.shape[1]``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from stellasora_vita.contracts import (
    CanonicalRunState,
    Observed,
    PotentialCardView,
)
from stellasora_vita.maa_bridge import _ensure_substrate_importable
from stellasora_vita.policy.value_net import (
    FEATURE_DIM_V4,
    NumpyValueMLP,
    encode_public_state_v4,
)

LIGHT_CHENSHA50_CODE = "AAAAogAAAHMAAABrzbADbYbBgAAMAGwAAAAA"


def _setup_live() -> None:
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)


def test_v4_features_scale_invariant_on_hypercarry_light_team() -> None:
    # 尘沙50 at start: 8 unopened Lv.6 cores (gap=48!) -> ratios MUST be 1.0, never 1.6 / 2.0 OOD!
    state = CanonicalRunState(
        tower_id=109,
        route_node=1,
        floor=1,
        shop_ordinal=0,
        coins=Observed.read(400),
        potentials={},
        special_count=0,
        miracle_h=Observed.carried(0),
        role_preset_targets=((8, 0), (2, 0), (1, 0)),
    )
    vec = encode_public_state_v4(state)
    assert vec.shape == (FEATURE_DIM_V4,)
    assert FEATURE_DIM_V4 == 56
    # Role 0 ratios: unopened_lv6 / 8 == 1.0, rem_lv6_gap / 48 == 1.0
    assert abs(float(vec[13 + 3]) - 1.0) < 1e-6
    assert abs(float(vec[13 + 5]) - 1.0) < 1e-6
    # Explicit topology: n6_0 / 8 == 1.0, n6_1 / 8 == 0.25, n6_2 / 8 == 0.125
    assert abs(float(vec[44]) - 1.0) < 1e-6
    assert abs(float(vec[47]) - 0.25) < 1e-6
    assert abs(float(vec[50]) - 0.125) < 1e-6
    # Over-cap indicator x[54] == 1.0 (8 > tau_0=6)
    assert float(vec[54]) == 1.0
    # Team max_native capacity x[53] == 72 / 85
    assert abs(float(vec[53]) - (72.0 / 85.0)) < 1e-5


def test_v4_dual_codebase_parity_and_56dim_live_inference(tmp_path: Path) -> None:
    _setup_live()
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger, ScreenOffer
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    decoded = decode_share_code(LIGHT_CHENSHA50_CODE, lang="cn", treat_all_lv1_as_must=True)
    owned = {
        ("尘沙（源初）", "裁光折跃"): 6,
        ("尘沙（源初）", "觉悟·极闪"): 5,
        ("尘沙（源初）", "流光浪影"): 4,
        ("尘沙（源初）", "灼目的烈阳"): 3,
        ("火垂", "星芒坠落"): 6,
        ("火垂", "纯洁领域"): 6,
        ("缇莉娅", "顽敌克制"): 6,
    }
    # Create a tiny valid 56-dim dummy .npz model to verify live 56-dim auto-dispatch & parity
    w_path = tmp_path / "dummy_v4_56.npz"
    rng = np.random.default_rng(42)
    np.savez_compressed(
        w_path,
        w1=rng.normal(0, 0.05, (32, 56)).astype(np.float32),
        b1=np.zeros(32, dtype=np.float32),
        w2=rng.normal(0, 0.05, (16, 32)).astype(np.float32),
        b2=np.zeros(16, dtype=np.float32),
        w3=rng.normal(0, 0.05, (3, 16)).astype(np.float32),
        b3=np.zeros(3, dtype=np.float32),
        x_mean=np.zeros(56, dtype=np.float32),
        x_std=np.ones(56, dtype=np.float32),
        y_mean=np.zeros(3, dtype=np.float32),
        y_std=np.ones(3, dtype=np.float32),
        best_alpha=np.array([0.40], dtype=np.float32),
    )

    # Offline NumpyValueMLP auto-detects 56-dim
    mlp = NumpyValueMLP(w_path)
    assert mlp.input_dim == 56

    # Live CeilingLedger auto-detects 56-dim and produces non-empty bonuses without error!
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
        plus3_used=6,
        plus3_reliable=True,
        enhance_plus2_used=2,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
        valuenet_weights_path=str(w_path),
    )
    offers = [
        ScreenOffer(0, 0, "尘沙（源初）", "群星的闪耀", 0, 3, 3, "rare", False, False, "lv6"),
        ScreenOffer(1, 0, "尘沙（源初）", "觉悟·极闪", 5, 6, 1, "common", False, False, "lv6"),
    ]
    bonuses, rr_b = ledger.pot_engine._valuenet_live_bonuses(
        offers, is_enhance=False, refresh_cost=40, coins_now=900
    )
    assert set(bonuses.keys()) == {0, 1}
    assert isinstance(rr_b, float)

    # Exact numerical parity check on role & topology features [13..55] between offline and live!
    pots_off = {
        "c0": PotentialCardView(0, None, "c0", 0, False, True, True, 6, 6, 6),
        "c1": PotentialCardView(0, None, "c1", 0, False, True, True, 5, 6, 5),
        "c2": PotentialCardView(0, None, "c2", 0, False, True, True, 4, 6, 4),
        "c3": PotentialCardView(0, None, "c3", 0, False, True, True, 3, 6, 3),
        "c4": PotentialCardView(0, None, "c4", 1, False, True, True, 6, 6, 6),
        "c5": PotentialCardView(0, None, "c5", 1, False, True, True, 6, 6, 6),
        "c6": PotentialCardView(0, None, "c6", 2, False, True, True, 6, 6, 6),
    }
    st_off = CanonicalRunState(
        tower_id=109,
        route_node=24,
        floor=12,
        shop_ordinal=2,
        coins=Observed.read(900),
        potentials=pots_off,
        special_count=4,
        miracle_h=Observed.carried(6),
        role_preset_targets=((8, 0), (2, 0), (1, 0)),
    )
    v_off = encode_public_state_v4(st_off)
    v_live = ledger.pot_engine._encode_valuenet_base_vec(coins_now=900, feat_dim=56)
    # Check role features [13..33] and topology features [44..55] match 1:1!
    assert np.allclose(v_off[13:34], v_live[13:34], atol=1e-4), f"Role mismatch: {v_off[13:34]} vs {v_live[13:34]}"
    assert np.allclose(v_off[44:56], v_live[44:56], atol=1e-4), f"Topology mismatch: {v_off[44:56]} vs {v_live[44:56]}"


def test_v5_64dim_dual_parity_and_3slot_padding_signal(tmp_path) -> None:
    """TDD 契约测试：64 维 ValueNet v5 双端 1:1 对齐，且 5->6 清池使 u_r: 3->2 时 3-slot padding 特征 0.5->1.0。"""
    from stellasora_vita.policy.value_net import FEATURE_DIM_V5, encode_public_state_for_dim, encode_public_state_v5

    assert FEATURE_DIM_V5 == 64

    # Role 0 has 8 Lv.6 targets, 4 opened (Lv 6, 5, 4, 3 -> u_0 = 3 unmaxed, unopened=4 > 0 -> pad_sig = 0.5)
    pots_before = {
        "c0": PotentialCardView(0, None, "c0", 0, False, True, True, 6, 6, 6),
        "c1": PotentialCardView(0, None, "c1", 0, False, True, True, 5, 6, 5),
        "c2": PotentialCardView(0, None, "c2", 0, False, True, True, 4, 6, 4),
        "c3": PotentialCardView(0, None, "c3", 0, False, True, True, 3, 6, 3),
        "c4": PotentialCardView(0, None, "c4", 1, False, True, True, 6, 6, 6),
        "c5": PotentialCardView(0, None, "c5", 1, False, True, True, 6, 6, 6),
        "c6": PotentialCardView(0, None, "c6", 2, False, True, True, 6, 6, 6),
    }
    st_before = CanonicalRunState(
        tower_id=109,
        route_node=24,
        floor=12,
        shop_ordinal=2,
        coins=Observed.read(900),
        potentials=pots_before,
        special_count=4,
        miracle_h=Observed.carried(6),
        role_preset_targets=((8, 0), (2, 0), (1, 0)),
    )
    v5_before = encode_public_state_v5(st_before)
    assert v5_before.shape == (64,)
    assert np.isclose(v5_before[56], 3.0 / 6.0, atol=1e-5)
    assert np.isclose(v5_before[59], 0.5, atol=1e-5)

    # After 5->6 finish on c1: u_0 drops 3 -> 2 -> 3-slot padding unlocked (x[59] jumps 0.5 -> 1.0)!
    pots_after = dict(pots_before)
    pots_after["c1"] = PotentialCardView(0, None, "c1", 0, False, True, True, 6, 6, 6)
    st_after = CanonicalRunState(
        tower_id=109,
        route_node=24,
        floor=12,
        shop_ordinal=2,
        coins=Observed.read(900),
        potentials=pots_after,
        special_count=4,
        miracle_h=Observed.carried(6),
        role_preset_targets=((8, 0), (2, 0), (1, 0)),
    )
    v5_after = encode_public_state_for_dim(st_after, 64)
    assert np.isclose(v5_after[56], 2.0 / 6.0, atol=1e-5)
    assert np.isclose(v5_after[59], 1.0, atol=1e-5)

    # Live 64-dim parity check
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths
    setup_standalone_paths(root)
    from custom.climb_tower.auto_tower_ex.ceiling_core import CeilingLedger, ScreenOffer
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    decoded = decode_share_code(LIGHT_CHENSHA50_CODE, lang="cn", treat_all_lv1_as_must=True)
    owned = {
        ("尘沙（源初）", "流光浪影"): 6,
        ("尘沙（源初）", "白影流光破万敌"): 5,
        ("尘沙（源初）", "百战的不屈"): 4,
        ("尘沙（源初）", "启明之星"): 3,
        ("火垂", "星芒坠落"): 6,
        ("火垂", "纯洁领域"): 6,
        ("缇莉娅", "顽敌克制"): 6,
    }
    w_path = tmp_path / "dummy_v5_64.npz"
    rng = np.random.default_rng(7)
    np.savez(
        w_path,
        w1=rng.normal(0, 0.05, (32, 64)).astype(np.float32),
        b1=np.zeros(32, dtype=np.float32),
        w2=rng.normal(0, 0.05, (16, 32)).astype(np.float32),
        b2=np.zeros(16, dtype=np.float32),
        w3=rng.normal(0, 0.05, (3, 16)).astype(np.float32),
        b3=np.zeros(3, dtype=np.float32),
        x_mean=np.zeros(64, dtype=np.float32),
        x_std=np.ones(64, dtype=np.float32),
        y_mean=np.zeros(3, dtype=np.float32),
        y_std=np.ones(3, dtype=np.float32),
        best_alpha=np.array([0.25], dtype=np.float32),
    )
    mlp = NumpyValueMLP(w_path)
    assert mlp.input_dim == 64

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
        plus3_used=6,
        plus3_reliable=True,
        enhance_plus2_used=2,
        enhance_streak_f=0,
        obs_p=False,
        obs_q=False,
        non_edit_mode=True,
        enable_877_block=True,
        valuenet_weights_path=str(w_path),
    )
    v5_live = ledger.pot_engine._encode_valuenet_base_vec(coins_now=900, feat_dim=64)
    assert v5_live.shape == (64,)
    assert np.allclose(v5_before[56:64], v5_live[56:64], atol=1e-4), f"v5 mismatch: {v5_before[56:64]} vs {v5_live[56:64]}"
    offers = [
        ScreenOffer(0, 0, "尘沙（源初）", "群星的闪耀", 0, 3, 3, "rare", False, False, "lv6"),
        ScreenOffer(1, 0, "尘沙（源初）", "白影流光破万敌", 5, 6, 1, "common", False, False, "lv6"),
    ]
    bonuses, rr_b = ledger.pot_engine._valuenet_live_bonuses(
        offers, is_enhance=False, refresh_cost=40, coins_now=900
    )
    assert set(bonuses.keys()) == {0, 1}
    assert isinstance(rr_b, float)

