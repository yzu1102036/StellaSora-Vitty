"""Phase 2 Pillar 1: 5-Archetype Multi-Structure CRN Benchmark Suite.

Evaluates policies across 5 distinct team topologies & disc combinations on identical
Common Random Number (CRN) seeds to guarantee zero-shot generalization without
overfitting to a single Wind team preset.

Usage:
    python scripts/benchmark_five_archetypes.py --episodes 500 --policies awei_no877,awei_877
"""

from __future__ import annotations

import argparse
import statistics
import time

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import DecisionPolicy
from stellasora_vita.policy.awei_formula import AweiFormulaPolicy
from stellasora_vita.policy.value_net import ValueNetPolicy
from stellasora_vita.sim.world_model import EpisodeSummary, PresetTeamSpec, WorldSimulator


def _build_policy(name: str) -> DecisionPolicy:
    key = name.strip().lower()
    if key == "awei_no877":
        return AweiFormulaPolicy(enable_877_block=False, policy_id="awei_no877")
    if key == "awei_877":
        return AweiFormulaPolicy(enable_877_block=True, policy_id="awei_877")
    if key == "valuenet_v3":
        return ValueNetPolicy(policy_id="valuenet_v3")
    if key == "valuenet_v4":
        return ValueNetPolicy("data/models/awei_valuenet_v4_universal.npz", policy_id="valuenet_v4")
    if key == "valuenet_v6":
        return ValueNetPolicy("data/models/awei_valuenet_v6_universal.npz", policy_id="valuenet_v6")
    raise ValueError(f"Unknown policy name: {name}")


def _summarize_episodes(spec: PresetTeamSpec, policy_id: str, eps: list[EpisodeSummary]) -> dict[str, float]:
    n = max(1, len(eps))
    max_nat = spec.max_native_effective_grabs
    mean_nat = statistics.fmean(e.native_effective_grabs for e in eps)
    mean_raw = statistics.fmean(e.total_raw_grabs for e in eps)
    mean_score = statistics.fmean(e.final_build_score for e in eps)
    mean_conc = statistics.fmean(e.final_concerto_l for e in eps)
    all_open = sum(1 for e in eps if e.all_cores_opened) / n * 100.0
    r9000 = sum(1 for e in eps if e.final_build_score >= 9000) / n * 100.0
    # Scale-invariant near-graduation metric: within 3 of max_native AND all_open AND Rainbow >=9000
    near_max_thresh = max_nat - 3
    near_max_r9 = sum(
        1
        for e in eps
        if e.all_cores_opened and e.final_build_score >= 9000 and e.native_effective_grabs >= near_max_thresh
    ) / n * 100.0
    full_max_r9 = sum(
        1
        for e in eps
        if e.all_cores_opened and e.final_build_score >= 9000 and e.native_effective_grabs >= max_nat
    ) / n * 100.0
    return {
        "max_nat": float(max_nat),
        "mean_nat": mean_nat,
        "nat_pct": (mean_nat / max(1, max_nat)) * 100.0,
        "mean_raw": mean_raw,
        "all_open": all_open,
        "r9000": r9000,
        "mean_score": mean_score,
        "mean_conc": mean_conc,
        "near_max_r9": near_max_r9,
        "full_max_r9": full_max_r9,
    }


def run_suite(policy_names: list[str], *, episodes: int = 500, base_seed: int = 2026, suite: str = "five") -> None:
    cat = GameCatalog()
    if suite == "real6":
        archetypes = PresetTeamSpec.real_six_elements()
    elif suite == "all8":
        archetypes = PresetTeamSpec.real_six_elements() + (
            PresetTeamSpec.archetype_dual_carry(),
            PresetTeamSpec.archetype_heavy_mech(),
        )
    else:
        archetypes = PresetTeamSpec.five_archetypes()
    t0 = time.perf_counter()

    print(
        f"=== Phase 2: Multi-Structure CRN Benchmark [{suite}, {len(archetypes)} teams] "
        f"({episodes} eps/team, seeds {base_seed}..{base_seed + episodes - 1}) ==="
    )

    agg: dict[str, list[dict[str, float]]] = {p: [] for p in policy_names}

    for spec in archetypes:
        sim = WorldSimulator(cat, preset_spec=spec)
        print(f"\n[{spec.name}] max_native={spec.max_native_effective_grabs} group={spec.tower_group} discs={spec.main_disc_ids}")
        print(
            f"{'Policy':16s} | {'Native':>13s} | {'Raw':>5s} | {'AllOpen':>7s} | "
            f"{'R9000':>6s} | {'Score':>6s} | {'Conc':>4s} | {'NearMax+R9':>10s} | {'FullMax+R9':>10s}"
        )
        print("-" * 102)
        for pname in policy_names:
            pol = _build_policy(pname)
            eps = [sim.run_episode(pol, seed=base_seed + i) for i in range(episodes)]
            m = _summarize_episodes(spec, pol.policy_id, eps)
            agg[pname].append(m)
            print(
                f"{pol.policy_id:16s} | "
                f"{m['mean_nat']:5.2f}/{int(m['max_nat']):2d}({m['nat_pct']:4.1f}%) | "
                f"{m['mean_raw']:5.2f} | "
                f"{m['all_open']:6.1f}% | "
                f"{m['r9000']:5.1f}% | "
                f"{m['mean_score']:6.1f} | "
                f"{m['mean_conc']:4.2f} | "
                f"{m['near_max_r9']:9.1f}% | "
                f"{m['full_max_r9']:9.1f}%",
                flush=True,
            )

    print("\n=== Macro Average Across All 5 Archetypes ===")
    print(
        f"{'Policy':16s} | {'Nat%':>7s} | {'MeanNat':>7s} | {'AllOpen':>7s} | "
        f"{'R9000':>6s} | {'Score':>6s} | {'Conc':>4s} | {'NearMax+R9':>10s} | {'FullMax+R9':>10s}"
    )
    print("-" * 92)
    for pname in policy_names:
        ms = agg[pname]
        print(
            f"{pname:16s} | "
            f"{statistics.fmean(m['nat_pct'] for m in ms):6.2f}% | "
            f"{statistics.fmean(m['mean_nat'] for m in ms):7.2f} | "
            f"{statistics.fmean(m['all_open'] for m in ms):6.1f}% | "
            f"{statistics.fmean(m['r9000'] for m in ms):5.1f}% | "
            f"{statistics.fmean(m['mean_score'] for m in ms):6.1f} | "
            f"{statistics.fmean(m['mean_conc'] for m in ms):4.2f} | "
            f"{statistics.fmean(m['near_max_r9'] for m in ms):9.1f}% | "
            f"{statistics.fmean(m['full_max_r9'] for m in ms):9.1f}%"
        )
    print(f"\nElapsed: {time.perf_counter() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Structure CRN Benchmark")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=2026)
    parser.add_argument("--policies", type=str, default="awei_no877,awei_877")
    parser.add_argument("--suite", choices=("five", "real6", "all8"), default="five")
    args = parser.parse_args()
    names = [p.strip() for p in args.policies.split(",") if p.strip()]
    run_suite(names, episodes=args.episodes, base_seed=args.seed_start, suite=args.suite)


if __name__ == "__main__":
    main()
