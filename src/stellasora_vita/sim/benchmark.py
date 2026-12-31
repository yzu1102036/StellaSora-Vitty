"""CRN paired Monte Carlo benchmark & SuperVita 11-target sim-vs-real audit.

Attribution:
- CRN benchmark structure and 11-target empirical validation table:
  SuperVita (Yukikumo10/StellaSoraAutoTower) / CALIBRATION.md §13.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from stellasora_vita.contracts import DecisionPolicy
from stellasora_vita.sim.world_model import EpisodeSummary, WorldSimulator

# CALIBRATION.md §13: SuperVita 160-run empirical targets (mean, acceptable band)
SUPERVITA_TARGETS: dict[str, tuple[float, float]] = {
    "f5_coins": (1579.5, 450.0),
    "f12_coins": (2305.9, 650.0),
    "f19_coins": (2730.1, 800.0),
    "f20_coins": (1901.5, 750.0),
    "final_score": (9461.8, 1400.0),
    "final_notes": (190.6, 55.0),
    "gamble_650_win_rate": (0.470, 0.15),
    "rainbow_9000_rate": (0.821, 0.25),
}


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    policy_id: str
    episodes: int
    mean_build_score: float
    p50_build_score: float
    mean_effective_u: float
    mean_concerto_l: float
    mean_final_notes: float
    rainbow_9000_rate: float
    l34_rate: float
    l36_rate: float
    mean_f5_coins: float
    mean_f12_coins: float
    mean_f19_coins: float
    mean_f20_coins: float
    gamble_win_rate: float
    discrepancies: dict[str, str]
    completed_episodes: int = 0
    abort_rate: float = 0.0
    max_native_grabs: int = 81
    mean_native_grabs: float = 0.0
    p50_native_grabs: float = 0.0
    p90_native_grabs: float = 0.0
    mean_total_raw_grabs: float = 0.0
    all_cores_opened_rate: float = 0.0
    grad_78_native_rainbow_rate: float = 0.0
    grad_80_native_rainbow_rate: float = 0.0
    grad_80_raw_rainbow_rate: float = 0.0


def run_crn_benchmark(
    sim: WorldSimulator,
    policy: DecisionPolicy,
    *,
    num_episodes: int = 200,
    base_seed: int = 2026,
) -> BenchmarkReport:
    """Run ``num_episodes`` Common Random Number (CRN) episodes for ``policy``."""
    results: list[EpisodeSummary] = [
        sim.run_episode(policy, seed=base_seed + i)
        for i in range(num_episodes)
    ]
    raw_completed = [r for r in results if not r.gave_up]
    completed = raw_completed or results
    abort_rate = (len(results) - len(raw_completed)) / max(1, len(results))

    scores = [r.final_build_score for r in completed]
    mean_score = statistics.fmean(scores)
    p50_score = statistics.median(scores)
    mean_u = statistics.fmean(r.final_effective_u for r in completed)
    mean_l = statistics.fmean(r.final_concerto_l for r in completed)
    mean_notes = statistics.fmean(r.final_notes for r in completed)
    r9000 = sum(1 for r in completed if r.final_build_score >= 9000) / len(completed)
    r34 = sum(1 for r in completed if r.final_build_rank >= 34) / len(completed)
    r36 = sum(1 for r in completed if r.final_build_rank >= 36) / len(completed)

    native_list = sorted(r.native_effective_grabs for r in completed)
    mean_native = statistics.fmean(native_list)
    p50_native = float(statistics.median(native_list))
    p90_idx = min(len(native_list) - 1, max(0, int(0.90 * len(native_list))))
    p90_native = float(native_list[p90_idx])
    max_native = completed[0].max_native_effective_grabs if completed else 81
    mean_raw = statistics.fmean(r.total_raw_grabs for r in completed)
    all_open_rate = sum(1 for r in completed if r.all_cores_opened) / len(completed)
    grad_78_native = sum(
        1
        for r in completed
        if (not r.gave_up) and r.final_build_score >= 9000 and r.all_cores_opened and r.native_effective_grabs >= 78
    ) / len(completed)
    grad_80_native = sum(
        1
        for r in completed
        if (not r.gave_up) and r.final_build_score >= 9000 and r.all_cores_opened and r.native_effective_grabs >= 80
    ) / len(completed)
    grad_80_raw = sum(
        1
        for r in completed
        if (not r.gave_up) and r.final_build_score >= 9000 and r.all_cores_opened and r.total_raw_grabs >= 80
    ) / len(completed)

    f5 = statistics.fmean(r.f5_coins for r in completed)
    f12 = statistics.fmean(r.f12_coins for r in completed)
    f19 = statistics.fmean(r.f19_coins for r in completed)
    f20 = statistics.fmean(r.f20_coins for r in completed)

    tot_att = sum(r.gamble_105_attempts for r in results)
    tot_win = sum(r.gamble_105_wins for r in results)
    g_rate = (tot_win / tot_att) if tot_att > 0 else 0.0

    observed = {
        "f5_coins": f5,
        "f12_coins": f12,
        "f19_coins": f19,
        "f20_coins": f20,
        "final_score": mean_score,
        "final_notes": mean_notes,
        "gamble_650_win_rate": g_rate,
        "rainbow_9000_rate": r9000,
    }
    discrepancies: dict[str, str] = {}
    for metric, (target, tol) in SUPERVITA_TARGETS.items():
        val = observed[metric]
        if abs(val - target) > tol:
            discrepancies[metric] = f"sim={val:.2f} vs real={target:.2f} (tol=±{tol:.2f})"

    return BenchmarkReport(
        policy_id=policy.policy_id,
        episodes=len(results),
        mean_build_score=mean_score,
        p50_build_score=p50_score,
        mean_effective_u=mean_u,
        mean_concerto_l=mean_l,
        mean_final_notes=mean_notes,
        rainbow_9000_rate=r9000,
        l34_rate=r34,
        l36_rate=r36,
        mean_f5_coins=f5,
        mean_f12_coins=f12,
        mean_f19_coins=f19,
        mean_f20_coins=f20,
        gamble_win_rate=g_rate,
        discrepancies=discrepancies,
        completed_episodes=len(raw_completed),
        abort_rate=abort_rate,
        max_native_grabs=max_native,
        mean_native_grabs=mean_native,
        p50_native_grabs=p50_native,
        p90_native_grabs=p90_native,
        mean_total_raw_grabs=mean_raw,
        all_cores_opened_rate=all_open_rate,
        grad_78_native_rainbow_rate=grad_78_native,
        grad_80_native_rainbow_rate=grad_80_native,
        grad_80_raw_rainbow_rate=grad_80_raw,
    )
