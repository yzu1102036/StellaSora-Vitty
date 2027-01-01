"""Unified, UI-agnostic service layer shared by CLI, MCP Server, and Desktop GUI.

Design principles:
- Single source of truth for environment checks, preset decoding, checkpoint
  inspection, recent report parsing, and single-flight tower job lifecycle.
- Zero UI (Qt) or protocol (MCP) imports so every frontend stays thin and easy
  to maintain.
"""

from __future__ import annotations

import ctypes
import json
import re
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from stellasora_vita.perception.capture import game_executable
from stellasora_vita.maa_bridge import (
    MaaRunOptions,
    decode_preset_preview,
    resolve_runtime_root,
    resolve_user_data_root,
    run_maa_self_check,
    run_maa_tower,
)
from stellasora_vita.policy.value_net import default_valuenet_path

ELEMENT_TO_TOWER_NAME: dict[str, str] = {
    "水": "水风塔",
    "风": "水风塔",
    "火": "火暗塔",
    "暗": "火暗塔",
    "光": "光土塔",
    "地": "光土塔",
}

DEFAULT_CHECKPOINT_MAX_AGE_SEC: float = 6 * 3600.0
_MAX_RECENT_LOGS = 120


def enable_per_monitor_dpi_awareness() -> bool:
    """Enable Windows Per-Monitor V2 DPI awareness to prevent 125%/150% scaling drift."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (HANDLE)(-4)
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return True
    except Exception:
        pass
    try:
        return bool(ctypes.windll.user32.SetProcessDPIAware())
    except Exception:
        return False


def is_current_process_admin() -> bool:
    """Return True if the current process is running with Windows Administrator privileges."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def default_log_dir() -> Path:
    """Return writable default logs directory (safe under Admin / shortcuts / frozen)."""
    return resolve_user_data_root() / "logs"


def default_gui_presets_path() -> Path:
    """Return writable default saved GUI presets path."""
    return resolve_user_data_root() / "config" / "gui_presets.json"


def is_window_process_admin(hwnd: int) -> bool | None:
    """Detect whether the process owning ``hwnd`` is elevated (Admin).

    Returns ``True`` if elevated, ``False`` if standard user, or ``None`` if
    indeterminate. When our own process is non-admin and ``OpenProcess`` /
    ``OpenProcessToken`` fails with ``ERROR_ACCESS_DENIED (5)``, the target
    window is treated as elevated (the exact root cause of ``GetLastError=5``
    during Win32 input injection).
    """
    if sys.platform != "win32" or not hwnd:
        return None
    try:
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD

        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
        advapi32.OpenProcessToken.restype = wintypes.BOOL
        advapi32.GetTokenInformation.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        advapi32.GetTokenInformation.restype = wintypes.BOOL

        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        if not pid.value:
            return None

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        TOKEN_QUERY = 0x0008
        TOKEN_ELEVATION = 20
        ERROR_ACCESS_DENIED = 5

        h_proc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not h_proc:
            err = ctypes.get_last_error()
            if err == ERROR_ACCESS_DENIED and not is_current_process_admin():
                return True
            return None

        try:
            h_token = wintypes.HANDLE(0)
            if not advapi32.OpenProcessToken(h_proc, TOKEN_QUERY, ctypes.byref(h_token)):
                err = ctypes.get_last_error()
                if err == ERROR_ACCESS_DENIED and not is_current_process_admin():
                    return True
                return None
            try:
                elevation = wintypes.DWORD(0)
                ret_len = wintypes.DWORD(0)
                ok = advapi32.GetTokenInformation(
                    h_token,
                    TOKEN_ELEVATION,
                    ctypes.byref(elevation),
                    ctypes.sizeof(elevation),
                    ctypes.byref(ret_len),
                )
                if not ok:
                    return None
                return bool(elevation.value)
            finally:
                kernel32.CloseHandle(h_token)
        finally:
            kernel32.CloseHandle(h_proc)
    except Exception:
        return None


def check_environment(
    *,
    substrate_root: Path | None = None,
    lang: str = "tw",
) -> dict[str, Any]:
    """Run full environment diagnostics for GUI, CLI, and MCP callers."""
    raw = run_maa_self_check(substrate_root=substrate_root, lang=lang)
    issues: list[dict[str, str]] = []

    maa_ok = bool(raw.get("ok"))
    if not maa_ok:
        issues.append(
            {
                "level": "error",
                "code": "maafw_init_failed",
                "message": "MaaFramework 资源或自定义节点初始化失败。",
                "hint": "请检查 maa_substrate 目录是否完整，或重新解压发布包。",
            }
        )

    if getattr(sys, "frozen", False):
        weights_path = resolve_runtime_root() / "data" / "models" / "awei_valuenet_v1.npz"
    else:
        weights_path = default_valuenet_path()
    weights_ok = weights_path.is_file()
    if not weights_ok:
        issues.append(
            {
                "level": "warning",
                "code": "valuenet_weights_missing",
                "message": f"未找到 ValueNet 权重文件：{weights_path.name}。",
                "hint": "将自动回退至白盒 877 策略；建议重新解压确保 data/models/awei_valuenet_v1.npz 存在。",
            }
        )

    self_is_admin = is_current_process_admin()
    game_is_admin: bool | None = None
    admin_mismatch = False
    resolution_status = "no_window"

    win = raw.get("xtlr_window")
    if not win:
        issues.append(
            {
                "level": "error",
                "code": "game_window_not_found",
                "message": f"未检测到可见的星塔旅人（{game_executable(lang)}）游戏窗口。",
                "hint": "请先启动游戏并确保窗口未被最小化。",
            }
        )
    else:
        hwnd = int(win.get("hwnd") or 0)
        game_is_admin = is_window_process_admin(hwnd)
        if game_is_admin is True and not self_is_admin:
            admin_mismatch = True
            issues.append(
                {
                    "level": "error",
                    "code": "admin_mismatch",
                    "message": "权限不匹配：游戏正以管理员身份运行，但本软件为普通权限。",
                    "hint": "请关闭本软件后，右键选择「以管理员身份运行」。",
                }
            )

        w = int(win.get("client_width") or 0)
        h = int(win.get("client_height") or 0)
        asp = win.get("aspect") or {}
        if not asp.get("ok"):
            resolution_status = "invalid_aspect"
            issues.append(
                {
                    "level": "error",
                    "code": "invalid_aspect_ratio",
                    "message": f"游戏窗口分辨率 {w}×{h}（{asp.get('ratio_label', '非16:9')}）不是 16:9 比例。",
                    "hint": "请在游戏设置中切换为 1920×1080（推荐）或 1280×720 窗口化。",
                }
            )
        elif (w, h) != (1920, 1080):
            resolution_status = "non_1080p_warning"
            issues.append(
                {
                    "level": "warning",
                    "code": "non_1080p_resolution",
                    "message": f"当前窗口为 {w}×{h}（16:9 兼容）。",
                    "hint": "理论兼容，但推荐使用 1920×1080 窗口化以获得最稳定的实机识别效果。",
                }
            )
        else:
            resolution_status = "ok"

    has_error = any(item["level"] == "error" for item in issues)
    return {
        "ready_to_run": not has_error,
        "maa_ok": maa_ok,
        "valuenet_weights_ok": weights_ok,
        "valuenet_weights_path": str(weights_path),
        "self_is_admin": self_is_admin,
        "game_is_admin": game_is_admin,
        "admin_mismatch": admin_mismatch,
        "resolution_status": resolution_status,
        "xtlr_window": win,
        "issues": issues,
        "raw": raw,
    }


def decode_preset_info(
    preset_code: str,
    *,
    lang: str = "tw",
    substrate_root: Path | None = None,
) -> dict[str, Any]:
    """Decode and validate an in-game preset share code with user-friendly error messages."""
    cleaned = (preset_code or "").strip()
    if not cleaned:
        raise ValueError("请先粘贴游戏内的潜能预设码。")

    try:
        decoded = decode_preset_preview(cleaned, lang=lang, substrate_root=substrate_root)
    except Exception as exc:
        msg = str(exc)
        if "unknown" in msg.lower() or "未找到" in msg or "catalog" in msg.lower():
            raise ValueError(
                f"预设码中包含当前底表尚未收录的新旅人或潜能 ID（{msg}）。请检查预设码是否完整，或更新底表。"
            ) from exc
        raise ValueError(f"预设码格式无效，请确认已完整复制游戏内潜能预设码（{msg}）。") from exc

    raw_trekkers = decoded.get("trekkers") or []
    if len(raw_trekkers) != 3:
        raise ValueError("预设码解析异常：未识别到完整的 3 名旅人，请重新复制预设码。")

    trekkers_summary: list[dict[str, Any]] = []
    missing_names: list[str] = []
    for idx, tk in enumerate(raw_trekkers):
        tid = tk.get("id")
        name = str(tk.get("name") or "").strip()
        if not name or name.startswith("未知") or name == str(tid):
            missing_names.append(str(tid))
        role = "主控" if idx == 0 else f"援护{idx}"
        pink_cores = list(tk.get("pink_cores") or [])
        lv6 = list(tk.get("lv6_cores") or [])
        lv1 = list(tk.get("lv1_must_have") or [])
        hearts = list(tk.get("heart_marked") or [])

        trekkers_summary.append(
            {
                "id": tid,
                "name": name or f"旅人#{tid}",
                "role": role,
                "pink_cores": pink_cores,
                "lv6_targets": lv6,
                "lv1_targets": lv1,
                "heart_targets": hearts,
            }
        )

    if missing_names:
        raise ValueError(
            f"预设码包含未知旅人 ID（{', '.join(missing_names)}），可能是游戏新版本角色，需更新底表 tower8_trekker_catalog.json。"
        )

    element = str(decoded.get("element") or "").strip()
    tower_name = ELEMENT_TO_TOWER_NAME.get(element, "未知属性塔")
    has_embedded_discs = bool(decoded.get("main_disc_ids"))

    return {
        "ok": True,
        "preset_code": cleaned,
        "element": element,
        "tower_name": tower_name,
        "trekkers": trekkers_summary,
        "has_embedded_discs": has_embedded_discs,
        "note": "只需提供旅人与潜能预设码，秘纹会在进入爬塔时自动按你当前实际装备识别。",
        "raw": decoded,
    }


def inspect_checkpoint(
    log_dir: Path | None = None,
    *,
    preset_code: str | None = None,
    max_age_sec: float = DEFAULT_CHECKPOINT_MAX_AGE_SEC,
) -> dict[str, Any]:
    """Inspect whether a valid, non-expired crash-recovery checkpoint exists."""
    cp_path = Path(log_dir if log_dir is not None else default_log_dir()) / "u650_checkpoint.json"
    base_result: dict[str, Any] = {
        "available": False,
        "path": str(cp_path),
        "age_minutes": None,
        "share_code": "",
        "shop_visits": 0,
        "owned_count": 0,
        "has_progress": False,
        "gamble_650_triggered": False,
        "reason": "",
    }
    if not cp_path.is_file():
        base_result["reason"] = "未发现本地断点快照。"
        return base_result

    try:
        data = json.loads(cp_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            base_result["reason"] = "本地断点快照格式无效。"
            return base_result
        if data.get("in_progress") is False:
            base_result["reason"] = "本地断点快照对应的对局已结束。"
            return base_result
        saved_at = float(data.get("saved_at") or 0.0)
        shop_visits = int(data.get("shop_visits") or 0)
    except Exception:
        base_result["reason"] = "本地断点快照已损坏。"
        return base_result

    now = time.time()
    if saved_at <= 0 or (now - saved_at) > max_age_sec:
        base_result["reason"] = "本地断点快照已过期（超过 6 小时）。"
        return base_result

    cp_code = str(data.get("share_code") or "").strip()
    if preset_code is not None and preset_code.strip() and cp_code != preset_code.strip():
        base_result["share_code"] = cp_code
        base_result["reason"] = "本地断点快照对应的预设码与当前预设码不一致。"
        return base_result

    owned = data.get("owned_potentials")
    owned_count = len(owned) if isinstance(owned, (dict, list)) else 0

    return {
        "available": True,
        "path": str(cp_path),
        "age_minutes": round(max(0.0, (now - saved_at) / 60.0), 1),
        "share_code": cp_code,
        "shop_visits": shop_visits,
        "owned_count": owned_count,
        "has_progress": bool(shop_visits >= 1 or owned_count >= 1),
        "gamble_650_triggered": bool(data.get("gamble_650_triggered", False)),
        "reason": "检测到 6 小时内有效中断快照，可无损断点续行。",
    }


_HEADER_RE = re.compile(
    r"^\[(?P<ts>[^\]]+)\].*?队伍:\s*(?P<team>[^(|]+?)\s*\((?P<elem>[^)]+)\)\s*\|\s*Lv\.(?P<raw_lv>\d+)\s*\|\s*(?P<raw_sc>\d+)分\s*\|\s*总抓\s*(?P<grabs>\d+)"
)
_EVAL_RE = re.compile(
    r"战力指数\s*(?P<ci>[\d.]+)\s*\|\s*改档后核心缺\s*(?P<miss>\d+)\s*级.*?预估改档后\s*Lv\.(?P<est_lv>\d+)\s*\((?P<est_sc>\d+)分\)(?:\s*\|\s*结算处理：(?P<act>.+))?"
)
_CONC_RE = re.compile(r"协奏总级数\s*(?P<conc>\d+→\d+)")


def parse_recent_reports(
    log_dir: Path | None = None,
    *,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Parse structured settlement summaries from ``爬塔纪录日志.txt`` (newest first)."""
    report_file = Path(log_dir if log_dir is not None else default_log_dir()) / "爬塔纪录日志.txt"
    if not report_file.is_file():
        return []

    try:
        text = report_file.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []

    blocks = [b.strip() for b in re.split(r"={20,}", text) if b.strip()]
    parsed: list[dict[str, Any]] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        header_match = _HEADER_RE.search(lines[0])
        if not header_match:
            continue

        item: dict[str, Any] = {
            "timestamp": header_match.group("ts").strip(),
            "team": header_match.group("team").strip(),
            "element": header_match.group("elem").strip(),
            "raw_level": int(header_match.group("raw_lv")),
            "raw_score": int(header_match.group("raw_sc")),
            "total_grabs": int(header_match.group("grabs")),
            "est_level": int(header_match.group("raw_lv")),
            "est_score": int(header_match.group("raw_sc")),
            "is_rainbow": int(header_match.group("raw_sc")) >= 9000,
            "core_missing": None,
            "combat_index": None,
            "concerto_summary": "",
            "settlement_action": "",
            "raw_text": block,
        }

        for line in lines[1:]:
            if "【冲顶评估】" in line:
                m_eval = _EVAL_RE.search(line)
                if m_eval:
                    est_sc = int(m_eval.group("est_sc"))
                    item["combat_index"] = float(m_eval.group("ci"))
                    item["core_missing"] = int(m_eval.group("miss"))
                    item["est_level"] = int(m_eval.group("est_lv"))
                    item["est_score"] = est_sc
                    item["is_rainbow"] = est_sc >= 9000
                    if m_eval.group("act"):
                        item["settlement_action"] = m_eval.group("act").strip()
            elif "【音符改档估算】" in line:
                m_conc = _CONC_RE.search(line)
                if m_conc:
                    item["concerto_summary"] = m_conc.group("conc")

        parsed.append(item)

    parsed.reverse()
    return parsed[: max(1, int(limit))]


@dataclass(frozen=True, slots=True)
class TowerRunRequest:
    """Validated parameters for a single or looped tower farming job."""

    preset_code: str
    runs: int = 1
    party_index: int = -1               # -1 = auto-match party, 0 = keep current, 1..6 = explicit slot
    enable_650_abort: bool = False
    resume_checkpoint: bool = False     # True only when resuming a valid <6h crash checkpoint
    policy: str = "valuenet"
    controller_type: str = "auto"
    enable_auto_decompose: bool = False
    keep_top_k: int = 5
    lang: str = "tw"
    log_dir: Path = field(default_factory=default_log_dir)
    quiet_stdout: bool = False


@dataclass
class _JobRecord:
    job_id: str
    request: TowerRunRequest
    state: str = "running"              # running | stopping | succeeded | stopped | failed
    started_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    finished_at: str | None = None
    exit_code: int | None = None
    current_node: str = ""
    error: str = ""
    recent_logs: deque[str] = field(default_factory=lambda: deque(maxlen=_MAX_RECENT_LOGS))
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


RunnerFn = Callable[[TowerRunRequest, threading.Event, Callable[[str, dict[str, Any]], None]], int]


def _default_maa_runner(
    req: TowerRunRequest,
    stop_event: threading.Event,
    on_event: Callable[[str, dict[str, Any]], None],
) -> int:
    opts = MaaRunOptions(
        policy=req.policy,
        preset_code=req.preset_code.strip(),
        party_index=int(req.party_index),
        loop_count=max(1, int(req.runs)),
        start_inside_tower=bool(req.resume_checkpoint),
        controller_type=req.controller_type,
        enable_650_abort=bool(req.enable_650_abort),
        enable_auto_decompose=bool(req.enable_auto_decompose),
        keep_top_k=max(2, min(15, int(req.keep_top_k))),
        lang=req.lang,
        log_dir=Path(req.log_dir),
    )
    return run_maa_tower(
        opts,
        stop_event=stop_event,
        on_event=on_event,
        quiet_stdout=bool(req.quiet_stdout),
    )


class TowerJobManager:
    """Single-flight background job controller shared by GUI and MCP server."""

    def __init__(
        self,
        *,
        runner_fn: RunnerFn | None = None,
        log_dir: Path | None = None,
    ) -> None:
        self._runner_fn: RunnerFn = runner_fn or _default_maa_runner
        self._default_log_dir: Path = Path(log_dir) if log_dir is not None else default_log_dir()
        self._lock = threading.RLock()
        self._jobs: dict[str, _JobRecord] = {}
        self._active_job_id: str | None = None
        self._last_job_id: str | None = None
        self._listeners: list[Callable[[str, dict[str, Any]], None]] = []

    def add_listener(self, callback: Callable[[str, dict[str, Any]], None]) -> None:
        with self._lock:
            self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[str, dict[str, Any]], None]) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def _notify(self, kind: str, payload: dict[str, Any]) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(kind, payload)
            except Exception:
                pass

    def start_job(self, req: TowerRunRequest) -> dict[str, Any]:
        if not (req.preset_code or "").strip():
            raise ValueError("预设码不能为空。")
        if req.runs < 1:
            raise ValueError("运行局数必须 >= 1。")
        if req.party_index not in (-1, 0, 1, 2, 3, 4, 5, 6):
            raise ValueError("编队槽位必须是 -1（自动匹配）、0（当前编队）或 1~6。")

        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.state in ("running", "stopping"):
                    raise RuntimeError(f"已有爬塔任务正在运行（job_id={active.job_id}），请先停止当前任务。")

            job_id = uuid.uuid4().hex[:12]
            rec = _JobRecord(job_id=job_id, request=req)
            self._jobs[job_id] = rec
            self._active_job_id = job_id
            self._last_job_id = job_id

            def _on_event(kind: str, payload: dict[str, Any]) -> None:
                with self._lock:
                    if kind == "node" and payload.get("node"):
                        rec.current_node = str(payload["node"])
                    elif kind == "log":
                        ts = payload.get("ts") or datetime.now().strftime("%H:%M:%S")
                        lvl = str(payload.get("level") or "info").upper()
                        msg = str(payload.get("message") or "")
                        rec.recent_logs.append(f"[{ts}][{lvl}] {msg}")
                        if lvl == "ERROR" and msg:
                            rec.error = msg
                self._notify(kind, {"job_id": job_id, **payload})

            def _worker() -> None:
                try:
                    code = int(self._runner_fn(req, rec.stop_event, _on_event))
                    with self._lock:
                        rec.exit_code = code
                        if rec.stop_event.is_set() or code == 2:
                            rec.state = "stopped"
                        elif code == 0:
                            rec.state = "succeeded"
                        else:
                            rec.state = "failed"
                except Exception as exc:
                    with self._lock:
                        rec.exit_code = 1
                        rec.state = "failed"
                        rec.error = str(exc)
                        rec.recent_logs.append(f"[ERROR] {exc}")
                finally:
                    with self._lock:
                        rec.finished_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        snap = self._snapshot_unlocked(rec)
                    self._notify("job_state", snap)
                    with self._lock:
                        if self._active_job_id == job_id:
                            self._active_job_id = None

            t = threading.Thread(target=_worker, name=f"tower-job-{job_id}", daemon=True)
            rec.thread = t
            t.start()
            return self._snapshot_unlocked(rec)

    def stop_job(self, job_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            target_id = job_id or self._active_job_id
            if not target_id or target_id not in self._jobs:
                return {"job_id": target_id, "state": "idle", "message": "当前没有正在运行的爬塔任务。"}
            rec = self._jobs[target_id]
            if rec.state in ("running", "stopping"):
                rec.state = "stopping"
                rec.stop_event.set()
            return self._snapshot_unlocked(rec)

    def get_status(self, job_id: str | None = None, *, report_limit: int = 5) -> dict[str, Any]:
        with self._lock:
            target_id = job_id or self._active_job_id or self._last_job_id
            if not target_id or target_id not in self._jobs:
                return {
                    "job_id": None,
                    "state": "idle",
                    "current_node": "",
                    "recent_logs": [],
                    "recent_reports": parse_recent_reports(self._default_log_dir, limit=report_limit),
                }
            rec = self._jobs[target_id]
            snap = self._snapshot_unlocked(rec)
        snap["recent_reports"] = parse_recent_reports(rec.request.log_dir, limit=report_limit)
        return snap

    def wait_for_idle(self, timeout: float = 5.0) -> bool:
        deadline = time.time() + max(0.0, timeout)
        while time.time() < deadline:
            with self._lock:
                aid = self._active_job_id
                rec = self._jobs.get(aid) if aid else None
                t = rec.thread if rec else None
            if t is None or not t.is_alive():
                return True
            t.join(timeout=0.05)
        return False

    def _snapshot_unlocked(self, rec: _JobRecord) -> dict[str, Any]:
        return {
            "job_id": rec.job_id,
            "state": rec.state,
            "started_at": rec.started_at,
            "finished_at": rec.finished_at,
            "exit_code": rec.exit_code,
            "current_node": rec.current_node,
            "error": rec.error,
            "runs": rec.request.runs,
            "party_index": rec.request.party_index,
            "enable_650_abort": rec.request.enable_650_abort,
            "recent_logs": list(rec.recent_logs),
        }
