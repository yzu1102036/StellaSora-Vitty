"""In-process MaaFramework v6 bridge uniting SuperVita / MaaStellaSora pipelines with CLI & logging.

Attribution:
- Underlying MaaFw v6 standalone engine, preset share-code decoder, 1-click shop bag
  harmony/note scanner, and continuous post-edit %DPS ceiling core:
  Yukikumo10/StellaSoraAutoTower (SuperVita, MIT) & MaaStellaSora/MaaStellaSora (MIT).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stellasora_vita.perception.capture import find_game_hwnd, game_executable, get_client_rect
from stellasora_vita.runtime.actuator import is_f10_pressed


def resolve_runtime_root() -> Path:
    """Resolve repository or PyInstaller frozen bundle root directory."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def resolve_user_data_root() -> Path:
    """Resolve writable directory for logs, reports, checkpoints, and saved GUI presets.

    Uses the executable directory when frozen (so 'Run as Administrator' or shortcuts
    never write into C:\\Windows\\System32) and the repository root in dev mode.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def default_substrate_root() -> Path:
    return resolve_runtime_root() / "maa_substrate"


def _ensure_substrate_importable(substrate_root: Path | None = None) -> Path:
    root = (substrate_root or default_substrate_root()).resolve()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


@dataclass(frozen=True, slots=True)
class MaaRunOptions:
    policy: str = "valuenet"              # "valuenet" | "awei" | "supervita" | "maa_preset"
    preset_code: str = ""
    forbidden_potentials: str = ""
    party_index: int = 0                  # 0 = keep current party, 1..6 = switch party
    loop_count: int = 1
    start_inside_tower: bool = False
    controller_type: str = "auto"         # "auto" | "win32_bg" | "win32_fg"
    enable_650_abort: bool = False
    enable_12f_abort: bool = False
    enable_f5_opening_abort: bool = False
    f5_min_effective_grabs: int = 5
    enable_auto_decompose: bool = False
    keep_top_k: int = 5
    god_roll_mode: bool = True
    min_record_level: int = 0
    min_potential_count: int = 0
    valuenet_weights_path: str = ""
    lang: str = "tw"
    log_dir: Path = Path("logs")


def run_maa_self_check(substrate_root: Path | None = None, *, lang: str = "tw") -> dict[str, Any]:
    """Run in-process MaaFw v6 resource, custom node, catalog, and PID-strict game check."""
    root = _ensure_substrate_importable(substrate_root)
    from runtime.maa_engine import StandaloneMaaEngine, inspect_game_aspect_ratio

    engine = StandaloneMaaEngine(project_root=root)
    summary = engine.run_self_check(lang=lang, platform="windows")

    # Augment with strict PID-verified game window check (never fooled by browser titles)
    xtlr = find_game_hwnd(game_executable(lang))
    if xtlr is not None:
        hwnd, title, exe = xtlr
        rect = get_client_rect(hwnd)
        summary["xtlr_window"] = {
            "hwnd": hwnd,
            "title": title,
            "exe": exe,
            "client_width": rect.width if rect else 0,
            "client_height": rect.height if rect else 0,
            "aspect": inspect_game_aspect_ratio(rect.width, rect.height) if rect else None,
        }
    else:
        summary["xtlr_window"] = None
    return summary


def decode_preset_preview(
    share_code: str,
    *,
    lang: str = "tw",
    treat_all_lv1_as_must: bool = True,
    substrate_root: Path | None = None,
) -> dict[str, Any]:
    """Decode a 27-byte or 59+-byte StellaSora preset share code using v2.3.0 catalog."""
    root = _ensure_substrate_importable(substrate_root)
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)
    from custom.climb_tower.auto_tower_ex.preset import decode_share_code

    return decode_share_code(share_code, lang=lang, treat_all_lv1_as_must=treat_all_lv1_as_must)


def _resolve_controller_type(requested: str) -> str:
    req = requested.strip().lower()
    if req in ("win32_bg", "win32_fg", "adb", "playcover"):
        return req
    from runtime.maa_engine import is_running_as_admin

    # Win32 background messaging requires elevation when game runs elevated;
    # fall back cleanly to foreground input when running without UAC elevation.
    return "win32_bg" if is_running_as_admin() else "win32_fg"


def _build_maa_preset_override(opts: MaaRunOptions) -> tuple[str, dict[str, Any]]:
    """Build entry node & pipeline override for zero-share-code screen-tag mode (MaaStellaSora preset)."""
    entry = "星塔_开始爬塔_agent" if opts.start_inside_tower else "星塔_入口_agent"
    loop_attach: dict[str, Any] = {"loop_count": max(1, int(opts.loop_count))}
    if opts.min_record_level > 0:
        loop_attach["min_record_level"] = int(opts.min_record_level)
    if opts.min_potential_count > 0:
        loop_attach["min_potential_count"] = int(opts.min_potential_count)

    override: dict[str, Any] = {
        "星塔_节点_选择潜能_agent": {
            "attach": {
                "handler": "preset",
                "environment": "tower_8",
                "max_refresh_count": 5,
                "reserved_coin": 0,
                "threshold_coef_str": "0.8",
                "threshold_decay_str": "0.05",
            }
        },
        "星塔_循环用节点_agent": {
            "attach": loop_attach,
        },
    }
    if opts.start_inside_tower:
        override["星塔_跳过进入星塔流程_agent"] = {"enabled": True}
    return entry, override


def run_maa_tower(
    opts: MaaRunOptions,
    *,
    substrate_root: Path | None = None,
    stop_event: threading.Event | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    quiet_stdout: bool = False,
) -> int:
    """Execute full-auto tower climbing via in-process MaaFramework v6 with F10 e-stop & JSONL logging."""
    def _emit_local(level: str, message: str) -> None:
        if not quiet_stdout:
            print(f"[{level.upper()}] {message}")
        if on_event is not None:
            on_event("log", {"ts": datetime.now().strftime("%H:%M:%S"), "level": level, "message": message})

    root = _ensure_substrate_importable(substrate_root)
    from runtime.maa_engine import (
        DEFAULT_ENTRY_NODE,
        RunConfig,
        StandaloneMaaEngine,
        _BridgeContextSink,
        _BridgeTaskerSink,
        build_pipeline_override,
        inspect_game_aspect_ratio,
    )
    from runtime.state_bridge import StateBridge
    from maa.tasker import Tasker

    target = game_executable(opts.lang)
    xtlr = find_game_hwnd(target)
    if xtlr is None:
        _emit_local("error", f"未检测到可见的 {target} 游戏窗口（请确认游戏已打开且未最小化）。")
        return 1

    hwnd, title, exe = xtlr
    rect = get_client_rect(hwnd)
    if rect is None:
        _emit_local("error", f"无法读取 {exe} 窗口客户区尺寸。")
        return 1

    asp = inspect_game_aspect_ratio(rect.width, rect.height)
    if not asp["ok"]:
        _emit_local(
            "error",
            f"检测到游戏分辨率 {rect.width}x{rect.height} ({asp['ratio_label']}) 非 16:9 比例，"
            "请设置为 1920x1080 或 1280x720 窗口化/无边框窗口化。",
        )
        return 1

    eff_policy = opts.policy
    if eff_policy in ("valuenet", "awei", "supervita") and not opts.preset_code.strip():
        _emit_local(
            "info",
            "未配置潜能预设分享码 (preset_code)，自动切换为 'maa_preset' 模式"
            "（直接按游戏内粉色【推荐】红标 + 商店/事件规则全自动爬塔；若需启用阿维877+ValueNet冲顶策略，请传入 --preset <分享码>）。",
        )
        eff_policy = "maa_preset"

    use_awei_non_edit = eff_policy in ("valuenet", "awei")
    vnet_path = ""
    if eff_policy == "valuenet":
        from stellasora_vita.policy.value_net import default_valuenet_path

        if opts.valuenet_weights_path:
            cand_p = Path(opts.valuenet_weights_path)
        elif getattr(sys, "frozen", False):
            cand_p = resolve_runtime_root() / "data" / "models" / "awei_valuenet_v1.npz"
        else:
            cand_p = default_valuenet_path()
        if cand_p.is_file():
            vnet_path = str(cand_p.resolve())
        else:
            _emit_local("warn", f"未找到 ValueNet 权重 {cand_p}，自动回退至白盒 'awei' 877 策略。")
            eff_policy = "awei"

    ctrl_type = _resolve_controller_type(opts.controller_type)
    opts.log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    jsonl_path = opts.log_dir / f"maa_run_{ts}_{eff_policy}.jsonl"

    bridge = StateBridge()
    engine = StandaloneMaaEngine(project_root=root, state_bridge=bridge)

    def _on_event(kind: str, payload: dict[str, Any]) -> None:
        rec = {"ts_utc": datetime.now(timezone.utc).isoformat(), "kind": kind, **payload}
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if on_event is not None:
            on_event(kind, payload)
        if not quiet_stdout:
            if kind == "log":
                print(f"[{payload.get('ts', '')}][{payload.get('level', 'info').upper()}] {payload.get('message', '')}")
            elif kind == "node" and payload.get("status") == "starting":
                print(f"  -> {payload.get('node', '')}")

    bridge.subscribe(_on_event)
    bridge.attach_logger()

    run_cfg = RunConfig(
        preset_code=opts.preset_code.strip(),
        lang=opts.lang,
        party_index=opts.party_index,
        enable_650_abort=opts.enable_650_abort,
        enable_12f_abort=opts.enable_12f_abort,
        enable_telemetry=False,
        controller_type=ctrl_type,
        hwnd_or_addr=hwnd,
        resume_checkpoint=True,
        start_inside_tower=opts.start_inside_tower,
        loop_count=max(1, opts.loop_count),
        god_roll_mode=opts.god_roll_mode,
        forbidden_list=opts.forbidden_potentials,
        record_log_path=str((opts.log_dir / "爬塔纪录日志.txt").resolve()),
        min_record_level=opts.min_record_level,
        min_potential_count=opts.min_potential_count,
        awei_non_edit_mode=use_awei_non_edit,
        enable_877_active_block=use_awei_non_edit,
        enable_f5_opening_abort=opts.enable_f5_opening_abort,
        f5_min_effective_grabs=opts.f5_min_effective_grabs,
        enable_auto_decompose=opts.enable_auto_decompose,
        keep_top_k=opts.keep_top_k,
        valuenet_weights_path=vnet_path,
    )

    _emit_local(
        "info",
        f"START policy={eff_policy} | controller={ctrl_type} | target={exe}(hwnd={hwnd}, {rect.width}x{rect.height}) "
        f"| loops={run_cfg.loop_count} | inside_tower={opts.start_inside_tower} | 按 F10 或 Ctrl+C 随时安全停止",
    )

    resource = engine.build_resource(lang=run_cfg.normalized_lang(), platform="windows")
    controller = engine.build_controller(run_cfg)
    if not controller.post_connection().wait().succeeded:
        _emit_local("error", f"MaaFw Win32Controller 连接失败 ({ctrl_type})。")
        return 1

    tasker = Tasker()
    t_sink = _BridgeTaskerSink(bridge)
    c_sink = _BridgeContextSink(bridge)
    tasker.add_sink(t_sink)
    tasker.add_context_sink(c_sink)
    if not tasker.bind(resource, controller):
        _emit_local("error", "MaaFw Tasker 绑定失败。")
        return 1

    if eff_policy in ("valuenet", "awei", "supervita"):
        entry_node = DEFAULT_ENTRY_NODE
        override = build_pipeline_override(run_cfg, project_root=root)
    else:
        entry_node, override = _build_maa_preset_override(opts)

    job = tasker.post_task(entry_node, override)
    stopped_by_user = False
    try:
        while not job.done:
            if stop_event is not None and stop_event.is_set():
                stopped_by_user = True
                _emit_local("info", "收到停止请求，正在通知 MaaFw 安全停止...")
                tasker.post_stop().wait()
                break
            if is_f10_pressed():
                stopped_by_user = True
                _emit_local("info", "检测到 F10 急停按键，正在通知 MaaFw 安全停止...")
                tasker.post_stop().wait()
                break
            time.sleep(0.25)
    except KeyboardInterrupt:
        stopped_by_user = True
        _emit_local("info", "收到 Ctrl+C，正在通知 MaaFw 安全停止...")
        tasker.post_stop().wait()
    finally:
        bridge.detach_logger()

    succeeded = bool(job.wait().succeeded)
    _emit_local("info", f"运行结束 (succeeded={succeeded})，结构化日志已保存至: {jsonl_path}")
    if stopped_by_user:
        return 2
    return 0 if succeeded else 1
