"""Tests for exact Fraction Bayesian belief updates and POMDP simulator invariants."""

from fractions import Fraction

import pytest

from stellasora_vita.belief import (
    update_coin_belief_aggregate,
    update_enhance_belief,
)
from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import CoinBelief, EnhanceBelief, ModelGapError
from stellasora_vita.policy.analytical_ev import AnalyticalEVPolicy
from stellasora_vita.sim.world_model import SimCalibrationConfig, WorldSimulator


def test_enhance_all_lv5_bayesian_exact_51_over_100() -> None:
    """CALIBRATION.md §6.2 exact worked example: prior (0,0) -> ambiguous 5->6 -> next P(+2)=51/100."""
    prior = EnhanceBelief(((0, 0, Fraction(1)),))
    post = update_enhance_belief(prior, observed_delta=None)
    dist_map = {(g, f): p for g, f, p in post.dist}
    assert dist_map == {(0, 1): Fraction(7, 10), (1, 0): Fraction(3, 10)}
    assert post.expected_plus2_prob_exact() == Fraction(51, 100)


def test_enhance_cap_5_reaches_zero_prob() -> None:
    b = EnhanceBelief(((4, 0, Fraction(1)),))
    b_after = update_enhance_belief(b, observed_delta=2)
    assert b_after.dist == ((5, 0, Fraction(1)),)
    assert b_after.expected_plus2_prob_exact() == Fraction(0)


def test_coin_belief_aggregate_f7_f8_merge() -> None:
    prior = CoinBelief(((0, 0, 0, Fraction(1)),))
    post = update_coin_belief_aggregate(prior, num_battles=2, observed_bonus_count=1)
    assert sum(p for _, _, _, p in post.dist) == Fraction(1)
    # Exactly 1 hit across 2 battles -> all posterior states have gC == 1
    assert all(g == 1 for g, _, _, _ in post.dist)


def test_simulator_competing_hypotheses_run_cleanly() -> None:
    cat = GameCatalog()
    pol = AnalyticalEVPolicy()
    for ev_model in ("supervita_30pct_per_battle", "tower_research_k_pity"):
        for coin_model in ("tower_research_30_101_pity", "supervita_50pct_scratch"):
            cfg = SimCalibrationConfig(
                event_trigger_model=ev_model,
                extra_coin_model=coin_model,
            )
            sim = WorldSimulator(cat, cfg)
            summary = sim.run_episode(pol, seed=101)
            assert summary.final_build_score > 0
            assert summary.decision_steps <= cfg.max_decision_steps
            assert summary.final_coins <= cfg.max_coins_cap
