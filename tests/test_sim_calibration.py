"""CRN paired benchmark test verifying AnalyticalEV beats OfficialVita on effective build U."""

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.policy.analytical_ev import AnalyticalEVPolicy
from stellasora_vita.policy.official_vita import OfficialVitaBaselinePolicy
from stellasora_vita.sim.benchmark import run_crn_benchmark
from stellasora_vita.sim.world_model import SimCalibrationConfig, WorldSimulator


def test_analytical_ev_beats_official_vita_on_crn_benchmark() -> None:
    cat = GameCatalog()
    sim = WorldSimulator(cat, SimCalibrationConfig())
    vita_rep = run_crn_benchmark(sim, OfficialVitaBaselinePolicy(), num_episodes=80, base_seed=2026)
    ev_rep = run_crn_benchmark(sim, AnalyticalEVPolicy(), num_episodes=80, base_seed=2026)

    assert ev_rep.mean_effective_u > vita_rep.mean_effective_u, (
        f"Expected AnalyticalEV U ({ev_rep.mean_effective_u:.2f}) > OfficialVita U ({vita_rep.mean_effective_u:.2f})"
    )
    assert ev_rep.mean_build_score >= 7000.0


def test_battle_note_drop_matches_live_concerto_calibration() -> None:
    """Sim-to-Real calibration guard: simulator concerto levels must match live 5-run range (6.0..10.5), not inflated 13+."""
    from stellasora_vita.policy.value_net import ValueNetPolicy

    cat = GameCatalog()
    sim = WorldSimulator(cat, SimCalibrationConfig())
    pol = ValueNetPolicy()
    eps = [sim.run_episode(pol, seed=2026 + i) for i in range(40)]
    avg_concerto = sum(e.final_concerto_l for e in eps) / len(eps)
    avg_score = sum(e.final_build_score for e in eps) / len(eps)
    assert 6.0 <= avg_concerto <= 10.5, (
        f"Uncalibrated battle note drop bias: mean concerto={avg_concerto:.2f} (live=7.4), mean score={avg_score:.1f}"
    )
