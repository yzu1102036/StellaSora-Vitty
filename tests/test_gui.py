"""Headless PySide6-Fluent-Widgets GUI tests using offscreen Qt."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PySide6 = pytest.importorskip("PySide6")
pytest.importorskip("qfluentwidgets")
from PySide6.QtWidgets import QApplication  # noqa: E402

from stellasora_vita.gui.main_window import MainWindow, _record_tier_style  # noqa: E402
from stellasora_vita.service import TowerJobManager, TowerRunRequest  # noqa: E402

VALID_LIGHT_PRESET = "AAAAogAAAHMAAABrzbADbYbBgAAMAGwAAAAA"


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _fake_env_ok() -> dict[str, Any]:
    return {
        "ready_to_run": True,
        "maa_ok": True,
        "valuenet_weights_ok": True,
        "self_is_admin": False,
        "game_is_admin": False,
        "admin_mismatch": False,
        "resolution_status": "ok",
        "xtlr_window": {"client_width": 1920, "client_height": 1080},
        "issues": [],
    }


def test_fluent_gui_preset_preview_shows_main_tag_without_element(qapp: QApplication, tmp_path: Path) -> None:
    mgr = TowerJobManager(runner_fn=lambda req, stop, cb: 0, log_dir=tmp_path)
    win = MainWindow(
        job_manager=mgr,
        env_checker=_fake_env_ok,
        log_dir=tmp_path,
        state_path=tmp_path / "gui_last_state.json",
    )
    try:
        assert win.action_btn.isEnabled() is False
        assert win.main_role_tag.isHidden() is True

        win.preset_input.setText("invalid!!!")
        qapp.processEvents()
        assert win.action_btn.isEnabled() is False
        assert "預設碼" in win.preview_label.text()

        win.preset_input.setText(VALID_LIGHT_PRESET)
        qapp.processEvents()
        assert win.action_btn.isEnabled() is True
        assert win.main_role_tag.isHidden() is False
        assert "破曉塵沙" in win.preview_label.text()
        assert "光土塔" not in win.preview_label.text()
    finally:
        win.close()


def test_fluent_gui_party_slot_selection(qapp: QApplication, tmp_path: Path) -> None:
    captured: list[TowerRunRequest] = []

    def fake_runner(req: TowerRunRequest, stop_event: threading.Event, on_event: Any) -> int:
        captured.append(req)
        return 0

    mgr = TowerJobManager(runner_fn=fake_runner, log_dir=tmp_path)
    win = MainWindow(
        job_manager=mgr,
        env_checker=_fake_env_ok,
        log_dir=tmp_path,
        state_path=tmp_path / "gui_last_state.json",
    )
    try:
        win.preset_input.setText(VALID_LIGHT_PRESET)
        win.party_buttons[4].click()
        qapp.processEvents()

        win.action_btn.click()
        assert mgr.wait_for_idle(timeout=2.0)
        qapp.processEvents()
        assert len(captured) == 1
        assert captured[0].lang == "tw"
        assert captured[0].party_index == 4
        assert captured[0].resume_checkpoint is False
    finally:
        win.close()


def test_fluent_gui_morphing_button_and_pure_pill_hud(qapp: QApplication, tmp_path: Path) -> None:
    started = threading.Event()

    def fake_runner(req: TowerRunRequest, stop_event: threading.Event, on_event: Any) -> int:
        on_event("log", {"ts": "12:00:00", "level": "error", "message": "编队 1 与预设不符"})
        started.set()
        while not stop_event.is_set():
            time.sleep(0.02)
        return 1

    mgr = TowerJobManager(runner_fn=fake_runner, log_dir=tmp_path)
    win = MainWindow(
        job_manager=mgr,
        env_checker=_fake_env_ok,
        log_dir=tmp_path,
        state_path=tmp_path / "gui_last_state.json",
    )
    try:
        win.preset_input.setText(VALID_LIGHT_PRESET)
        qapp.processEvents()

        win.action_btn.click()
        assert started.wait(timeout=2.0)
        qapp.processEvents()
        assert "停止" in win.action_btn.text()
        assert win.to_hud_btn.isHidden() is False
        assert win.to_hud_btn.objectName() == "ToHudBtn"
        assert "F10" in win.hud.stop_btn.text()
        assert "切換視窗" in win.run_tip_label.text() and "滑鼠" in win.run_tip_label.text()
        assert win.party_buttons[1].isEnabled() is False

        # Toggle into HUD -> verify progress -> expand back -> return to HUD -> stop from HUD
        win.to_hud_btn.click()
        qapp.processEvents()
        assert win.hud.isVisible() is True
        assert win.hud.progress_label.text() == "0 / 1 局"

        win.hud.expand_btn.click()
        qapp.processEvents()
        assert win.hud.isVisible() is False

        win.to_hud_btn.click()
        qapp.processEvents()
        assert win.hud.isVisible() is True

        win.hud.stop_btn.click()
        assert mgr.wait_for_idle(timeout=2.0)
        qapp.processEvents()
        assert "開始" in win.action_btn.text()
        assert win.hud.isVisible() is False
        assert win.party_buttons[1].isEnabled() is True
        assert "編隊 1 與預設不符" in win.log_view.toPlainText()
    finally:
        win.close()


def test_fluent_gui_persists_last_used_state_and_stepper(qapp: QApplication, tmp_path: Path) -> None:
    state_file = tmp_path / "gui_last_state.json"
    mgr = TowerJobManager(runner_fn=lambda req, stop, cb: 0, log_dir=tmp_path)
    win1 = MainWindow(job_manager=mgr, env_checker=_fake_env_ok, log_dir=tmp_path, state_path=state_file)
    try:
        win1.preset_input.setText(VALID_LIGHT_PRESET)
        win1.party_buttons[3].click()
        win1.runs_inc_btn.click()
        win1.runs_inc_btn.click()
        assert win1.runs_spin.value() == 3
        win1.runs_dec_btn.click()
        assert win1.runs_spin.value() == 2
        win1.abort_650_switch.setChecked(True)
    finally:
        win1.close()

    win2 = MainWindow(job_manager=mgr, env_checker=_fake_env_ok, log_dir=tmp_path, state_path=state_file)
    try:
        qapp.processEvents()
        assert win2.preset_input.text() == VALID_LIGHT_PRESET
        assert win2.party_buttons[3].isChecked() is True
        assert win2.runs_spin.value() == 2
        assert win2.abort_650_switch.isChecked() is True
    finally:
        win2.close()


def test_record_tier_colors_match_five_official_tiers_without_emoji() -> None:
    p_rainbow, q_rainbow = _record_tier_style(9000, 31)
    assert p_rainbow == "" and "#fecdd3" in q_rainbow and "#e9d5ff" in q_rainbow
    _, q_gold = _record_tier_style(8500, 29)
    assert "#f59e0b" in q_gold
    _, q_purple = _record_tier_style(4500, 15)
    assert "#a855f7" in q_purple
    _, q_blue = _record_tier_style(2500, 7)
    assert "#38bdf8" in q_blue
    _, q_green = _record_tier_style(1200, 3)
    assert "#4ade80" in q_green


def test_fluent_gui_blocks_start_when_env_not_ready(qapp: QApplication, tmp_path: Path) -> None:
    called = []
    mgr = TowerJobManager(runner_fn=lambda req, stop, cb: (called.append(1) or 0), log_dir=tmp_path)
    bad_env = lambda: {
        "ready_to_run": False,
        "admin_mismatch": True,
        "issues": [{"level": "error", "code": "admin_mismatch", "message": "权限不匹配", "hint": "请以管理员运行"}],
    }
    win = MainWindow(
        job_manager=mgr,
        env_checker=bad_env,
        log_dir=tmp_path,
        state_path=tmp_path / "gui_last_state.json",
    )
    try:
        win.preset_input.setText(VALID_LIGHT_PRESET)
        qapp.processEvents()
        assert win.admin_relaunch_btn.isHidden() is False
        win.action_btn.click()
        qapp.processEvents()
        assert called == []
        assert win.hud.isVisible() is False
    finally:
        win.close()


def test_fluent_gui_smart_resume_button_ignores_empty_snapshot(qapp: QApplication, tmp_path: Path) -> None:
    cp_file = tmp_path / "u650_checkpoint.json"
    # Empty 0-shop / 0-potential pre-tower snapshot must NOT show resume_btn
    cp_file.write_text(
        json.dumps({"saved_at": time.time() - 60, "share_code": VALID_LIGHT_PRESET, "shop_visits": 0, "owned_potentials": {}}),
        encoding="utf-8",
    )
    captured: list[TowerRunRequest] = []
    mgr = TowerJobManager(runner_fn=lambda req, stop, cb: (captured.append(req) or 0), log_dir=tmp_path)
    win = MainWindow(
        job_manager=mgr,
        env_checker=_fake_env_ok,
        log_dir=tmp_path,
        state_path=tmp_path / "gui_last_state.json",
    )
    try:
        win.preset_input.setText(VALID_LIGHT_PRESET)
        qapp.processEvents()
        assert win.resume_btn.isHidden() is True

        # Real in-tower progress -> resume_btn becomes visible & launches with resume_checkpoint=True
        cp_file.write_text(
            json.dumps(
                {
                    "saved_at": time.time() - 60,
                    "share_code": VALID_LIGHT_PRESET,
                    "shop_visits": 1,
                    "owned_potentials": {"p1": 3},
                }
            ),
            encoding="utf-8",
        )
        win._on_preset_changed(VALID_LIGHT_PRESET)
        qapp.processEvents()
        assert win.resume_btn.isHidden() is False

        win._confirm_resume_dialog = lambda: True  # type: ignore[method-assign]
        win.resume_btn.click()
        assert mgr.wait_for_idle(timeout=2.0)
        assert len(captured) == 1
        assert captured[0].resume_checkpoint is True
    finally:
        win.close()


def test_fluent_gui_shows_16_9_resize_button_on_16_10_and_refreshes(qapp: QApplication, tmp_path: Path) -> None:
    resized_hwnds: list[int] = []
    env_state = {"fixed": False}

    def fake_env() -> dict[str, Any]:
        if not env_state["fixed"]:
            return {
                "ready_to_run": False,
                "admin_mismatch": False,
                "resolution_status": "invalid_aspect",
                "xtlr_window": {"hwnd": 7788, "client_width": 1920, "client_height": 1200},
                "issues": [
                    {
                        "level": "error",
                        "code": "invalid_aspect_ratio",
                        "message": "游戏窗口分辨率 1920×1200（16:10）不是 16:9 比例。",
                        "hint": "请切换为 16:9 窗口化。",
                    }
                ],
            }
        return {
            "ready_to_run": True,
            "admin_mismatch": False,
            "resolution_status": "non_1080p_warning",
            "xtlr_window": {"hwnd": 7788, "client_width": 1600, "client_height": 900},
            "issues": [],
        }

    def fake_resizer(hwnd: int) -> dict[str, Any]:
        resized_hwnds.append(hwnd)
        env_state["fixed"] = True
        return {"ok": True, "target": (1600, 900), "actual": (1600, 900), "message": "已调整为 1600×900（16:9）"}

    mgr = TowerJobManager(runner_fn=lambda req, stop, cb: 0, log_dir=tmp_path)
    win = MainWindow(
        job_manager=mgr,
        env_checker=fake_env,
        window_resizer=fake_resizer,
        log_dir=tmp_path,
        state_path=tmp_path / "gui_last_state.json",
    )
    try:
        qapp.processEvents()
        assert win.resize_16_9_btn.isHidden() is False
        win.resize_16_9_btn.click()
        qapp.processEvents()
        assert resized_hwnds == [7788]
        assert win.resize_16_9_btn.isHidden() is True
    finally:
        win.close()


def test_fluent_gui_mute_game_switch_mutes_on_start_and_restores_on_finish(
    qapp: QApplication, tmp_path: Path
) -> None:
    events: list[tuple[str, int | None]] = []

    class FakeMuter:
        def mute_hwnd(self, hwnd: int) -> bool:
            events.append(("mute", hwnd))
            return True

        def restore(self) -> bool:
            events.append(("restore", None))
            return True

    env_with_hwnd = lambda: {
        **_fake_env_ok(),
        "xtlr_window": {"hwnd": 5566, "client_width": 1920, "client_height": 1080},
    }
    state_file = tmp_path / "gui_last_state.json"
    mgr = TowerJobManager(runner_fn=lambda req, stop, cb: 0, log_dir=tmp_path)
    win = MainWindow(
        job_manager=mgr,
        env_checker=env_with_hwnd,
        audio_muter=FakeMuter(),
        log_dir=tmp_path,
        state_path=state_file,
    )
    try:
        assert win.mute_game_switch.isChecked() is False
        win.preset_input.setText(VALID_LIGHT_PRESET)
        win.mute_game_switch.setChecked(True)
        qapp.processEvents()

        win.action_btn.click()
        assert mgr.wait_for_idle(timeout=2.0)
        qapp.processEvents()

        assert ("mute", 5566) in events
        assert ("restore", None) in events
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved["mute_game_during_run"] is True
    finally:
        win.close()


def test_fluent_gui_mute_game_switch_toggles_live_during_run(qapp: QApplication, tmp_path: Path) -> None:
    events: list[tuple[str, int | None]] = []
    started = threading.Event()

    class FakeMuter:
        def mute_hwnd(self, hwnd: int) -> bool:
            events.append(("mute", hwnd))
            return True

        def restore(self) -> bool:
            events.append(("restore", None))
            return True

    def slow_runner(req: TowerRunRequest, stop_event: threading.Event, on_event: Any) -> int:
        started.set()
        while not stop_event.is_set():
            time.sleep(0.02)
        return 0

    env_with_hwnd = lambda: {
        **_fake_env_ok(),
        "xtlr_window": {"hwnd": 8899, "client_width": 1920, "client_height": 1080},
    }
    mgr = TowerJobManager(runner_fn=slow_runner, log_dir=tmp_path)
    win = MainWindow(
        job_manager=mgr,
        env_checker=env_with_hwnd,
        audio_muter=FakeMuter(),
        log_dir=tmp_path,
        state_path=tmp_path / "gui_last_state.json",
    )
    try:
        win.preset_input.setText(VALID_LIGHT_PRESET)
        qapp.processEvents()
        win.action_btn.click()
        assert started.wait(timeout=2.0)
        qapp.processEvents()

        # Switch stays enabled while running and toggles audio immediately
        assert win.mute_game_switch.isEnabled() is True
        assert events == []

        win.mute_game_switch.setChecked(True)
        qapp.processEvents()
        assert events == [("mute", 8899)]

        win.mute_game_switch.setChecked(False)
        qapp.processEvents()
        assert events == [("mute", 8899), ("restore", None)]

        win.mute_game_switch.setChecked(True)
        qapp.processEvents()
        win.action_btn.click()
        assert mgr.wait_for_idle(timeout=2.0)
        qapp.processEvents()
        assert events == [("mute", 8899), ("restore", None), ("mute", 8899), ("restore", None)]
    finally:
        win.close()


def test_fluent_gui_silent_update_badge_shows_when_newer_version_found(
    qapp: QApplication, tmp_path: Path
) -> None:
    mgr = TowerJobManager(runner_fn=lambda req, stop, cb: 0, log_dir=tmp_path)
    win = MainWindow(
        job_manager=mgr,
        env_checker=_fake_env_ok,
        update_checker=lambda: {
            "has_update": True,
            "current": "1.0.1",
            "latest": "1.0.2",
            "release_url": "https://github.com/aerofrix/StellaSora-Vitty/releases/latest",
            "mirror_url": "https://pan.quark.cn/s/demo",
            "mirror_label": "夸克网盘下载",
            "notes": "修复若干问题",
        },
        log_dir=tmp_path,
        state_path=tmp_path / "gui_last_state.json",
    )
    try:
        deadline = time.time() + 2.0
        while win.update_btn.isHidden() and time.time() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert win.update_btn.isHidden() is False
        assert "1.0.2" in win.update_btn.text()
    finally:
        win.close()
