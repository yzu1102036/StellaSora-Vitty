"""Unified CLI for stellasora-vita (In-process MaaFw v6 live execution + v2.3.0 POMDP simulator)."""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import EarlyExitConfig, ObjectiveConfig
from stellasora_vita.maa_bridge import (
    MaaRunOptions,
    decode_preset_preview,
    resolve_user_data_root,
    run_maa_self_check,
    run_maa_tower,
)
from stellasora_vita.policy.analytical_ev import AnalyticalEVPolicy
from stellasora_vita.policy.awei_formula import AweiFormulaPolicy
from stellasora_vita.policy.official_vita import OfficialVitaBaselinePolicy
from stellasora_vita.policy.value_net import ValueNetPolicy, default_valuenet_path
from stellasora_vita.sim.benchmark import run_crn_benchmark
from stellasora_vita.sim.calibrator import audit_jsonl_logs
from stellasora_vita.sim.world_model import SimCalibrationConfig, WorldSimulator


def _repo_root() -> Path:
    from stellasora_vita.maa_bridge import resolve_runtime_root

    return resolve_runtime_root()


def _load_toml(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stellasora-vita",
        description="StellaSora D8 Auto-Tower CLI (In-process MaaFw v6 + v2.3.0+calibration POMDP Simulator)",
    )
    p.add_argument("--config", type=Path, default=_repo_root() / "config" / "default_d8.toml")
    p.add_argument("--sim-config", type=Path, default=_repo_root() / "config" / "sim_calibration.toml")

    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-check", action="store_true", help="Verify in-process MaaFw v6, OCR models, nodes, and game window")
    mode.add_argument("--decode-preset", type=str, metavar="CODE", help="Decode and preview an in-game preset share code")
    mode.add_argument("--benchmark", action="store_true", help="Run offline v2.3.0+calibration CRN simulator benchmark")
    mode.add_argument("--calibrate-logs", action="store_true", help="Audit JSONL logs against calibration priors")
    mode.add_argument("--single-run", action="store_true", help="Run 1 full-auto tower episode via MaaFw v6 (F10 e-stop)")
    mode.add_argument("--loop", action="store_true", help="Run multi-episode full-auto record farming via MaaFw v6")
    mode.add_argument("--mcp", action="store_true", help="Start the StellaSora-Vita MCP Server over stdio")
    mode.add_argument("--gui", action="store_true", help="Launch the minimal PySide6 desktop GUI")

    p.add_argument("--preset", type=str, default=None, help="In-game potential preset share code")
    p.add_argument("--team", type=str, default=None, help="Shortcut team name from config/teams.toml (e.g. 光/地/水/风/火/暗 or light/earth/water/wind/fire/dark or 1..6)")
    p.add_argument(
        "--policy",
        choices=("valuenet", "awei", "supervita", "maa_preset", "analytical_ev", "official_ev", "official_vita"),
        default=None,
        help="Decision policy: valuenet (default, RTX 3060 POMDP ValueNet + Awei 877) | awei | supervita | maa_preset",
    )
    p.add_argument("--controller", choices=("auto", "win32_bg", "win32_fg"), default=None, help="Win32 background or foreground controller")
    p.add_argument("--inside-tower", action="store_true", help="Start/resume directly inside an already-opened tower run")
    p.add_argument("--party", "--party-index", dest="party", type=int, default=None, help="Target party number 1..6 (0 = keep current)")
    p.add_argument("--runs", type=int, default=None, help="Override max loop count for --loop")
    p.add_argument(
        "--god-roll-abort",
        action="store_true",
        help="Enable Awei god-roll early-exit mode (650 fail abort + F5 5-card opening check + F12 checkpoint abort)",
    )
    p.add_argument("--enable-650-abort", action="store_true", help="Abort & restart early if pre-F5 650 coin gamble fails")
    p.add_argument("--enable-12f-abort", action="store_true", help="Abort & restart at F12 checkpoint if build falls short")
    p.add_argument(
        "--auto-decompose",
        action="store_true",
        help="Automatically unlock & decompose non-top-K settlement records to prevent hitting the 100-record cap",
    )
    p.add_argument(
        "--keep-top-k",
        type=int,
        default=None,
        help="Number of top records to keep per loop session when --auto-decompose is enabled (2..15, default 5)",
    )
    p.add_argument("--episodes", type=int, default=200, help="Episodes for --benchmark")
    return p


def resolve_team_shortcut(team_key: str, teams_path: Path | None = None) -> tuple[str, int, str]:
    """Resolve a ``--team`` shortcut (e.g. '光'/'fire'/'2') from ``config/teams.toml``.

    Returns ``(preset_code, party_index, description)``.
    """
    cfg_path = teams_path or (_repo_root() / "config" / "teams.toml")
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"未找到快捷编队配置 {cfg_path}。请先将 config/teams.example.toml 复制为 config/teams.toml 并填入你的预设码。"
        )
    with cfg_path.open("rb") as fh:
        raw = tomllib.load(fh)
    teams = raw.get("teams", {})
    needle = str(team_key or "").strip().lower()
    for key, info in teams.items():
        aliases = [str(a).strip().lower() for a in (info.get("aliases") or [])]
        if needle == str(key).strip().lower() or needle in aliases:
            return (
                str(info.get("preset_code", "")).strip(),
                int(info.get("party_index", 0)),
                str(info.get("desc", key)),
            )
    valid = ", ".join(f"{k}({'/'.join(str(a) for a in (v.get('aliases') or [])[:2])})" for k, v in teams.items())
    raise ValueError(f"Unknown --team '{team_key}'. Available teams: {valid}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.mcp:
        from stellasora_vita.mcp_server import main as mcp_main

        return mcp_main([])

    if args.gui:
        from stellasora_vita.gui.app import main as gui_main

        return gui_main([])

    cfg = _load_toml(args.config)
    lang = str(cfg.get("maa", {}).get("lang", "tw"))
    if args.self_check:
        res = run_maa_self_check(lang=lang)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if args.decode_preset:
        try:
            decoded = decode_preset_preview(args.decode_preset, lang=lang)
            print(json.dumps(decoded, ensure_ascii=False, indent=2))
            return 0
        except ValueError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
            return 1

    if args.benchmark:
        catalog = GameCatalog()
        obj_raw = cfg.get("objective", {})
        obj = ObjectiveConfig(
            mode=str(obj_raw.get("mode", "combat_effective")),
            w_effective_u=float(obj_raw.get("w_effective_u", 1.0)),
            w_concerto_l=float(obj_raw.get("w_concerto_l", 2.0)),
            w_build_score=float(obj_raw.get("w_build_score", 0.05)),
            target_build_rank=int(obj_raw.get("target_build_rank", 34)),
            target_effective_u=int(obj_raw.get("target_effective_u", 0)),
        )
        ee_raw = cfg.get("early_exit", {})
        ee = EarlyExitConfig(
            enabled=bool(ee_raw.get("enabled", False)),
            exit_on_105_fail=bool(ee_raw.get("exit_on_105_fail", False)),
            min_f12_coins=int(ee_raw.get("min_f12_coins", 0)),
        )
        sim = WorldSimulator(catalog, SimCalibrationConfig.from_toml(args.sim_config))
        bench_policies = [
            OfficialVitaBaselinePolicy(),
            AnalyticalEVPolicy(obj, ee),
            AweiFormulaPolicy(enable_877_block=False),
            AweiFormulaPolicy(enable_877_block=True, god_roll_abort=args.god_roll_abort),
        ]
        if default_valuenet_path().is_file():
            bench_policies.append(ValueNetPolicy(god_roll_abort=args.god_roll_abort))
        for pol in bench_policies:
            rep = run_crn_benchmark(sim, pol, num_episodes=args.episodes)
            print(
                f"[{rep.policy_id:20s}] comp={rep.completed_episodes}/{rep.episodes} "
                f"| native={rep.mean_native_grabs:.2f}/{rep.max_native_grabs} (P50={rep.p50_native_grabs:.0f}, P90={rep.p90_native_grabs:.0f}) "
                f"| raw={rep.mean_total_raw_grabs:.2f} | all_open={rep.all_cores_opened_rate:.1%} "
                f"| >=9000={rep.rainbow_9000_rate:.1%} (score={rep.mean_build_score:.0f}) "
                f"| grad78_nat={rep.grad_78_native_rainbow_rate:.1%} | grad80_raw={rep.grad_80_raw_rainbow_rate:.1%}"
            )
        return 0

    if args.calibrate_logs:
        log_dir = _repo_root() / cfg.get("runtime", {}).get("log_dir", "logs")
        audit = audit_jsonl_logs(log_dir)
        print(f"[CALIBRATOR] parsed={audit.episodes_parsed} metrics={audit.metrics}")
        for d in audit.discrepancies:
            print(f"  - {d}")
        return 0

    # Live MaaFw v6 execution (--single-run or --loop)
    rt = cfg.get("runtime", {})
    obj_raw = cfg.get("objective", {})
    ee_raw = cfg.get("early_exit", {})
    maa_raw = cfg.get("maa", {})

    team_preset = None
    team_party = None
    team_desc = None
    if args.team is not None:
        team_preset, team_party, team_desc = resolve_team_shortcut(args.team)

    preset_code = (
        args.preset
        if args.preset is not None
        else (team_preset if team_preset is not None else str(maa_raw.get("preset_code", "")))
    )
    policy_name = args.policy or str(maa_raw.get("live_policy", "valuenet"))
    if policy_name not in ("valuenet", "awei", "supervita", "maa_preset"):
        policy_name = "valuenet" if preset_code.strip() else "maa_preset"

    god_abort = bool(args.god_roll_abort or ee_raw.get("enabled", False))
    loop_cnt = 1 if args.single_run else int(args.runs or rt.get("max_runs", 20))
    eff_party = (
        args.party
        if args.party is not None
        else (team_party if team_party is not None else int(maa_raw.get("party_index", 0)))
    )
    if team_desc is not None:
        print(f"[TEAM] 已加载快捷编队: {team_desc} (party={eff_party})")
    opts = MaaRunOptions(
        policy=policy_name,
        preset_code=preset_code,
        forbidden_potentials=str(maa_raw.get("forbidden_potentials", "")),
        party_index=int(eff_party),
        loop_count=loop_cnt,
        start_inside_tower=bool(args.inside_tower or maa_raw.get("start_inside_tower", False)),
        controller_type=str(args.controller or maa_raw.get("controller_type", "auto")),
        enable_650_abort=bool(god_abort or args.enable_650_abort or ee_raw.get("exit_on_105_fail", False)),
        enable_12f_abort=bool(god_abort or args.enable_12f_abort or ee_raw.get("enable_12f_abort", False)),
        enable_f5_opening_abort=bool(god_abort or ee_raw.get("enable_f5_opening_abort", False)),
        f5_min_effective_grabs=int(ee_raw.get("min_f5_effective_grabs", 5)),
        enable_auto_decompose=bool(args.auto_decompose or maa_raw.get("enable_auto_decompose", False)),
        keep_top_k=max(2, min(15, int(args.keep_top_k if args.keep_top_k is not None else maa_raw.get("keep_top_k", 5)))),
        god_roll_mode=bool(maa_raw.get("god_roll_mode", True)),
        min_record_level=int(obj_raw.get("target_build_rank", 0)) if args.loop else 0,
        min_potential_count=int(obj_raw.get("target_effective_u", 0)) if args.loop else 0,
        lang=lang,
        log_dir=resolve_user_data_root() / str(rt.get("log_dir", "logs")),
    )
    return run_maa_tower(opts)


if __name__ == "__main__":
    raise SystemExit(main())
